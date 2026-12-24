// MILo topology is discrete. Keep the original site indices for interpolation.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Delaunay_triangulation_3.h>
#include <CGAL/Triangulation_vertex_base_with_info_3.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <limits>
#include <vector>

namespace py = pybind11;
using Geometry = CGAL::Exact_predicates_inexact_constructions_kernel;
using Site = CGAL::Triangulation_vertex_base_with_info_3<int, Geometry>;
using Cells = CGAL::Triangulation_data_structure_3<Site, CGAL::Delaunay_triangulation_cell_base_3<Geometry>>;
using Topology = CGAL::Delaunay_triangulation_3<Geometry, Cells>;

py::array_t<int> delaunay(py::array_t<float, py::array::c_style> vertices) {
    auto xyz = vertices.unchecked<2>();
    if (xyz.shape(1)!=3 || xyz.shape(0)<4 || xyz.shape(0)>std::numeric_limits<int>::max())
        throw std::invalid_argument("Expected MILo [N,3] sites");
    Topology tet;
    {
        py::gil_scoped_release release;
        std::vector<std::pair<Geometry::Point_3,int>> sites;
        sites.reserve(xyz.shape(0));
        for (int i=0; i<xyz.shape(0); ++i)
            sites.emplace_back(Geometry::Point_3(xyz(i,0),xyz(i,1),xyz(i,2)),i);
        tet.insert(sites.begin(),sites.end());
        if (tet.dimension()!=3) throw std::invalid_argument("Degenerate MILo pivot volume");
    }
    py::array_t<int> result({py::ssize_t(tet.number_of_finite_cells()),py::ssize_t(4)});
    auto out=result.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        py::ssize_t i=0;
        for(auto c=tet.finite_cells_begin();c!=tet.finite_cells_end();++c,++i)
            for(int j=0;j<4;++j) out(i,j)=c->vertex(j)->info();
    }
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("delaunay", &delaunay);
}
