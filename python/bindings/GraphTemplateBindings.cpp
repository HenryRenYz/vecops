// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/graph/Liveness.h"
#include "vecops/graph/ShapeProgram.h"
#include <pybind11/stl.h>
#include <array>
#include <initializer_list>
#include <utility>
#include <algorithm>
#include <stdexcept>
#include <vector>

#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {

py::object checked(PyObject* value) {
    if (!value)
        throw py::error_already_set();
    return py::reinterpret_steal<py::object>(value);
}

// Keep the row alive and its item array immutable while Python constructors
// run. Even a constructor that schedules other Python code cannot invalidate
// these pointers through a concurrent resize of the original packet list.
struct Row {
    py::object snapshot;
    PyObject* const* values;
    std::size_t size;

    explicit Row(py::handle input) : snapshot(take_snapshot(input)) {
        size = PyTuple_GET_SIZE(snapshot.ptr());
        values = PySequence_Fast_ITEMS(snapshot.ptr());
    }
    PyObject* operator[](std::size_t index) const { return values[index]; }

private:
    static py::object take_snapshot(py::handle input) {
        if (PyTuple_CheckExact(input.ptr()))
            return py::reinterpret_borrow<py::object>(input);
        if (!PyList_CheckExact(input.ptr()))
            throw std::invalid_argument("replay template row must be a plain sequence");
        return checked(PyList_AsTuple(input.ptr()));
    }
};

std::size_t table_index(PyObject* index, std::size_t size) {
    if (!PyLong_CheckExact(index))
        throw std::invalid_argument("invalid replay template table index");
    int overflow;
    auto value = PyLong_AsLongAndOverflow(index, &overflow);
    if (overflow || value < 0 || static_cast<std::size_t>(value) >= size)
        throw std::invalid_argument("invalid replay template table index");
    return static_cast<std::size_t>(value);
}

PyObject* table_entry(const Row& table, PyObject* index) {
    return table[table_index(index, table.size)];
}

void add_unique(py::dict& result, PyObject* identity, const py::object& item) {
    int exists = PyDict_Contains(result.ptr(), identity);
    if (exists < 0)
        throw py::error_already_set();
    if (exists)
        throw py::value_error("duplicate replay template identity: " + py::cast<std::string>(py::str(identity)));
    if (PyDict_SetItem(result.ptr(), identity, item.ptr()) < 0)
        throw py::error_already_set();
}

py::object make(py::handle type, PyObject* const* args, std::size_t count) {
    return checked(PyObject_Vectorcall(type.ptr(), args, count, nullptr));
}

py::object materialize(py::dict packet, py::handle metadata, py::handle scopes,
                       py::handle kinds, py::handle accesses, py::handle tensor_metadata,
                       py::handle tensor_value, py::handle tensor_use, py::handle event,
                       py::handle storage_value) {
    const Row geometry_table(metadata), scope_table(scopes), kind_table(kinds), access_table(accesses);
    const Row tensor_rows(packet["tensors"]), event_rows(packet["events"]), storage_rows(packet["storages"]);
    py::dict tensors, storages;
    for (std::size_t i = 0; i < tensor_rows.size; ++i) {
        const Row row(tensor_rows[i]);
        std::array<PyObject*, 14> fields;
        if (row.size != fields.size())
            throw std::invalid_argument("invalid packed replay tensor row");
        std::copy_n(row.values, row.size, fields.data());
        const Row geometry(table_entry(geometry_table, row[1]));
        auto typed_metadata = make(tensor_metadata, geometry.values, geometry.size);
        fields[1] = typed_metadata.ptr();
        fields[4] = table_entry(kind_table, row[4]);
        add_unique(tensors, row[0], make(tensor_value, fields.data(), row.size));
    }
    // Keep the dictionary compact through the adapter. A single immutable
    // operation row can serve many events, each with private attributes.
    const Row operations(packet["operations"]);
    std::vector<Row> dictionary;
    dictionary.reserve(operations.size);
    for (std::size_t i = 0; i < operations.size; ++i) {
        const auto& op = dictionary.emplace_back(operations[i]);
        if (op.size != 3 || !PyUnicode_CheckExact(op[0]) || !PyUnicode_CheckExact(op[1]) ||
            (op[2] != Py_None && !PyUnicode_CheckExact(op[2])))
            throw std::invalid_argument("invalid replay operation");
    }
    auto events = checked(PyList_New(event_rows.size));
    for (std::size_t i = 0; i < event_rows.size; ++i) {
        const Row row(event_rows[i]);
        if (row.size != 7 || !PyDict_CheckExact(row[6]))
            throw std::invalid_argument("invalid packed replay event row");
        const auto& op = dictionary[table_index(row[2], dictionary.size())];
        auto attributes = checked(PyDict_Copy(row[6]));
        if (op[2] != Py_None) {
            if (PyDict_GetItemString(attributes.ptr(), "schema"))
                throw std::invalid_argument("ambiguous replay operator schema");
            if (PyDict_SetItemString(attributes.ptr(), "schema", op[2]) != 0)
                throw py::error_already_set();
        }
        const Row use_rows(row[4]);
        auto uses = checked(PyList_New(use_rows.size));
        for (std::size_t j = 0; j < use_rows.size; ++j) {
            const Row use(use_rows[j]);
            std::array<PyObject*, 5> fields;
            if (use.size != fields.size())
                throw std::invalid_argument("invalid packed replay tensor use row");
            std::copy_n(use.values, use.size, fields.data());
            fields[1] = table_entry(access_table, use[1]);
            PyList_SET_ITEM(uses.ptr(), j, make(tensor_use, fields.data(), use.size).release().ptr());
        }
        const std::array<PyObject*, 8> fields{row[0], row[1], op[0], op[1], table_entry(scope_table, row[3]),
                                               uses.ptr(), row[5], attributes.ptr()};
        PyList_SET_ITEM(events.ptr(), i, make(event, fields.data(), fields.size()).release().ptr());
    }
    for (std::size_t i = 0; i < storage_rows.size; ++i) {
        const Row row(storage_rows[i]);
        if (row.size != 9)
            throw std::invalid_argument("invalid packed replay storage row");
        add_unique(storages, row[0], make(storage_value, row.values, row.size));
    }
    return py::make_tuple(std::move(events), std::move(tensors), std::move(storages));
}

class OperandDecoder {
public:
    OperandDecoder(py::handle ref, py::handle symbol) : ref_(ref), symbol_(symbol) {}

    py::object materialize(PyObject* value, unsigned depth = 0) {
        // Guard malformed packets before descending through native frames.
        if (depth == 128)
            throw std::invalid_argument("replay operand nesting is too deep");
        if (PyUnicode_CheckExact(value))
            return cached(refs_, value, [&]{ return make(ref_, &value, 1); });
        if (value == Py_None || PyBool_Check(value) || PyLong_CheckExact(value) || PyFloat_CheckExact(value))
            return py::reinterpret_borrow<py::object>(value);
        if (!PyList_CheckExact(value))
            throw std::invalid_argument("invalid compact replay operand");
        const Row row(value);
        if (!row.size || !PyLong_CheckExact(row[0]))
            throw std::invalid_argument("invalid compact replay operand");
        int overflow;
        const long tag = PyLong_AsLongAndOverflow(row[0], &overflow);
        if (overflow)
            throw std::invalid_argument("invalid replay operand tag");
        switch (tag) {
        case 1:
        case 2: {
            const auto size = row.size - 1;
            auto result = checked(tag == 1 ? PyTuple_New(size) : PyList_New(size));
            for (std::size_t i = 0; i < size; ++i) {
                auto item = materialize(row[i + 1], depth + 1);
                if (tag == 1)
                    PyTuple_SET_ITEM(result.ptr(), i, item.release().ptr());
                else
                    PyList_SET_ITEM(result.ptr(), i, item.release().ptr());
            }
            return result;
        }
        case 3: {
            if (row.size != 2)
                throw std::invalid_argument("invalid replay dictionary operand");
            const Row items(row[1]);
            py::dict result;
            for (std::size_t i = 0; i < items.size; ++i) {
                const Row pair(items[i]);
                if (pair.size != 2)
                    throw std::invalid_argument("invalid replay dictionary item");
                auto item = materialize(pair[1], depth + 1);
                const int exists = PyDict_Contains(result.ptr(), pair[0]);
                if (exists < 0)
                    throw py::error_already_set();
                if (exists)
                    throw std::invalid_argument("duplicate replay dictionary key");
                if (PyDict_SetItem(result.ptr(), pair[0], item.ptr()) < 0)
                    throw py::error_already_set();
            }
            return result;
        }
        case 4:
        case 5: {
            if (row.size != 2 || !PyUnicode_CheckExact(row[1]))
                throw std::invalid_argument("invalid replay symbol operand");
            auto& symbols = tag == 4 ? devices_ : torch_symbols_;
            return cached(symbols, row[1], [&]{ return make(symbol_, row.values, 2); });
        }
        case 6:
            if (row.size == 2 && PyUnicode_CheckExact(row[1]))
                return py::reinterpret_borrow<py::object>(row[1]);
            break;
        }
        throw std::invalid_argument("invalid replay operand tag");
    }

private:
    template <typename Make>
    static py::object cached(py::dict& table, PyObject* key, Make make_object) {
        if (auto* found = PyDict_GetItemWithError(table.ptr(), key))
            return py::reinterpret_borrow<py::object>(found);
        if (PyErr_Occurred())
            throw py::error_already_set();
        auto value = make_object();
        if (PyDict_SetItem(table.ptr(), key, value.ptr()) < 0)
            throw py::error_already_set();
        return value;
    }

    py::handle ref_, symbol_;
    py::dict refs_, devices_, torch_symbols_;
};

py::object materialize_instructions(py::handle rows, py::handle schemas,
                                    py::handle ref, py::handle symbol) {
    const Row instructions(rows), schema_table(schemas);
    std::vector<Row> schemas_snapshot;
    schemas_snapshot.reserve(schema_table.size);
    for (std::size_t i = 0; i < schema_table.size; ++i) {
        const auto& schema = schemas_snapshot.emplace_back(schema_table[i]);
        if (schema.size != 3)
            throw std::invalid_argument("invalid packed replay schema");
    }
    OperandDecoder operands(ref, symbol);
    auto result = checked(PyList_New(instructions.size));
    for (std::size_t i = 0; i < instructions.size; ++i) {
        const Row row(instructions[i]);
        if (row.size != 5)
            throw std::invalid_argument("invalid packed replay instruction");
        const auto& schema = schemas_snapshot[table_index(row[0], schemas_snapshot.size())];
        auto args = operands.materialize(row[2]);
        auto outputs = operands.materialize(row[3]);
        auto decoded = checked(PyTuple_Pack(7, row[1], schema[0], schema[1],
                                             schema[2], args.ptr(), outputs.ptr(), row[4]));
        PyList_SET_ITEM(result.ptr(), i, decoded.release().ptr());
    }
    return result;
}

} // namespace

PYBIND11_MODULE(_graph_template_native, module) {
    using namespace vecops::graph;
    using Size = ShapeProgram::Size;
    // Translate by name at the language boundary. Numeric instruction IDs
    // belong to the native evaluator and are never duplicated by callers.
    using Op = ShapeProgram::Op;
    py::dict opcodes;
    for (const auto& [name, op] : std::initializer_list<std::pair<const char*, Op>>{
             {"input", Op::input}, {"constant", Op::constant}, {"add", Op::add},
             {"sub", Op::subtract}, {"mul", Op::multiply}, {"floordiv", Op::floor_divide},
             {"mod", Op::modulo}, {"ceildiv", Op::ceil_divide}, {"min", Op::minimum},
             {"max", Op::maximum}, {"eq", Op::equal}, {"lt", Op::less}, {"le", Op::less_equal},
             {"bit_and", Op::bit_and}, {"select", Op::select}, {"bit_or", Op::bit_or},
             {"lshift", Op::shift_left}, {"rshift", Op::shift_right}, {"require_eq", Op::require_equal}})
        opcodes[name] = static_cast<Size>(op);
    module.attr("shape_opcodes") = opcodes;
    using Rows = std::vector<std::array<Size, 4>>;
    auto instructions = [](const Rows& rows) {
        std::vector<ShapeProgram::Instruction> code;
        code.reserve(rows.size());
        for (const auto& [op, a, b, c] : rows)
            code.push_back({static_cast<ShapeProgram::Op>(op), a, b, c});
        return code;
    };
    py::class_<ShapeProgram>(module, "ShapeProgram")
        .def(py::init([instructions](const std::vector<std::array<Size, 3>>& bounds, const Rows& rows) {
            std::vector<AxisGuard> axes;
            for (const auto& [low, high, step] : bounds)
                axes.push_back({0, low, high, step, 0, 0});
            return ShapeProgram(std::move(axes), instructions(rows));
        }))
        .def_static("block", [instructions](std::size_t arity, const Rows& rows) {
            return ShapeProgram::block(arity, instructions(rows));
        })
        .def("dependencies", &ShapeProgram::dependencies)
        .def("evaluate", [](const ShapeProgram& program, const std::vector<Size>& sizes) {
            return program.evaluate(sizes);
        });
    module.def("lifetimes", [](Index end, const std::vector<Index>& allocations, const std::vector<Value>& values,
                              const std::vector<Access>& reads, const std::vector<Access>& writes,
                              const std::vector<Scan>& scans) {
        auto out = analyze_liveness(end, allocations, values, reads, writes, scans);
        return std::make_pair(std::move(out.values), std::move(out.storage));
    });
    module.def("materialize_rows", &materialize);
    module.def("materialize_instructions", &materialize_instructions);
}
