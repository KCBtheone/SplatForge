"""Methods are recipes and factories, not runtime or trainer branches."""

from ..plugins import ComponentRegistry
from .ambisur import AmbiSuR
from .ambisur_tnt import AmbiSuRTNT
from .gof import GOF, PreviewGOF
from .gsdf import GSDF as ReferenceGSDF
from .radegs import RaDeGS
from .milo import MILo
from .pagas import PAGaS
from .qgs import QGS as ReferenceQGS
from .softgs import SoftGS
from .stochastic import GGGS as ReferenceGGGS, SOF as ReferenceSOF
from .sugar import SuGaR as ReferenceSuGaR
from .joint_recipes import GSDF, SuGaR
from .twodgs import TwoDGS as ReferenceTwoDGS
from .surface_splats import TwoDGS, QGS, SOF, GGGS
from .vcrgaus import VCRGauS
from .native import PGSR, UnbiasedSurfel

methods = ComponentRegistry("splatforge.methods")

_reference = {m.name: m for m in (ReferenceQGS, ReferenceTwoDGS, ReferenceSOF, ReferenceGGGS, ReferenceGSDF, ReferenceSuGaR)}


def recipe_for(name, backend):
    if name == "radegs" and backend == "gsplat-radegs-dtu":
        from .radegs import RaDeDTU
        return RaDeDTU
    if name == "gof" and backend and backend not in ("gof-rays", "cuda-gof-dtu"):
        return PreviewGOF
    reference = _reference.get(name)
    if reference is not None and backend == reference.default_config().render.backend:
        return reference
    return methods.get(name)


methods.register("radegs", RaDeGS)
methods.register("ambisur", AmbiSuR)
methods.register("ambisur-tnt", AmbiSuRTNT)
methods.register("gof", GOF)
methods.register("gsdf", GSDF)
methods.register("milo", MILo)
methods.register("pagas", PAGaS)
methods.register("qgs", QGS)
methods.register("2dgs", TwoDGS)
methods.register("softgs", SoftGS)
methods.register("sof", SOF)
methods.register("gggs", GGGS)
methods.register("sugar", SuGaR)
methods.register("vcrgaus", VCRGauS)
methods.register("pgsr", PGSR)
methods.register("unbiased-surfel", UnbiasedSurfel)

__all__ = ["methods", "RaDeGS", "AmbiSuR", "AmbiSuRTNT", "GOF", "GSDF", "MILo", "PAGaS", "QGS", "SoftGS", "SOF", "GGGS", "SuGaR", "TwoDGS", "VCRGauS", "PGSR", "UnbiasedSurfel"]
