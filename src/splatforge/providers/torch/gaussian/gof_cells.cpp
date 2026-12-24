// CPU Delaunay for the GOF field. Keep global vertex IDs but materialize only
// cells crossing the requested level, so the full volume stays in CGAL.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Delaunay_triangulation_3.h>
#include <CGAL/Triangulation_vertex_base_with_info_3.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <array>
#include <vector>
#include <limits>
#include <stdexcept>
#include <cstring>

namespace py = pybind11;
using Space = CGAL::Exact_predicates_inexact_constructions_kernel;
using Node = CGAL::Triangulation_vertex_base_with_info_3<int, Space>;
using Storage = CGAL::Triangulation_data_structure_3<Node, CGAL::Delaunay_triangulation_cell_base_3<Space>>;
using Mesh = CGAL::Delaunay_triangulation_3<Space, Storage>;
using Floats = py::array_t<float, py::array::c_style>;

py::array_t<int> boundary(Floats vertices, Floats field, float level) {
    auto p = vertices.unchecked<2>();
    auto f = field.unchecked<1>();
    const py::ssize_t n = p.shape(0);
    if (p.shape(1)!=3 || n<4 || n!=f.shape(0) || n>std::numeric_limits<int>::max())
        throw std::invalid_argument("Expected GOF coordinates [N,3] and N samples");
    std::vector<std::array<int,4>> active;
    {
        py::gil_scoped_release release;
        Mesh mesh;
        {
            std::vector<std::pair<Space::Point_3,int>> points;
            points.reserve(n);
            for (int i=0; i<n; ++i)
                points.emplace_back(Space::Point_3(p(i,0),p(i,1),p(i,2)), i);
            mesh.insert(points.begin(), points.end());
        }
        if (mesh.dimension()!=3) throw std::invalid_argument("Degenerate GOF volume");
        for(auto cell=mesh.finite_cells_begin();cell!=mesh.finite_cells_end();++cell) {
            std::array<int,4> ids;
            int positive=0;
            for(int j=0;j<4;++j) {
                ids[j]=cell->vertex(j)->info();
                positive+=f(ids[j])>level;
            }
            if (positive>0 && positive<4) active.push_back(ids);
        }
    }
    py::array_t<int> out({py::ssize_t(active.size()),py::ssize_t(4)});
    if (!active.empty()) std::memcpy(out.mutable_data(),active.data(),active.size()*sizeof(active[0]));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("boundary", &boundary);
}
