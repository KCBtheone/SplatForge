"""Entry point for running the official GSDF dependencies in their own environment."""

import json
from pathlib import Path
import sys


def _normal_loss(a, b):
    """Unoriented reciprocal normal supervision with a zero loss for no shared rays."""
    import torch

    if a.shape[0] == 0:
        return a.sum() + b.sum()
    dot = torch.einsum("nc,nc->n", a, b)
    scale = torch.linalg.vector_norm(a, dim=1) * torch.linalg.vector_norm(b, dim=1)
    return (1 - (dot / (scale + 1e-8)).abs()).mean()


def _train(payload, destination):
    import torch
    import pytorch_lightning as pl
    from omegaconf import OmegaConf

    import instant_nsr.datasets
    from instant_nsr.systems.neus import NeuSSystem
    from instant_nsr.utils.misc import load_config

    data, train = payload["data"], payload["train"]
    settings = load_config(data["profile"])
    if settings.system.name != "neus-system" or not settings.model.if_gaussian:
        raise ValueError("Choose a GSDF profile with both Scaffold-GS and the NeuS branch enabled")
    settings.dataset.root_dir = data["source"]
    settings.dataset.img_downscale = data["downscale"]
    settings.model.batch_image_sampling = False
    settings.model.using_pretrain = False
    settings.trainer.max_steps = train["steps"]
    settings.trainer.limit_val_batches = 0
    settings.trainer.num_sanity_val_steps = 0
    total = train["gaussian_warmup"] + train["steps"]
    sys.argv = [
        sys.argv[0], "--config", data["profile"], "--train", "--model_path", str(destination / "gs"),
        "--iterations", str(total), "--save_iterations", str(total), "--test_iterations", "-1", "studio",
    ]
    pl.seed_everything(settings.get("seed", 42))

    class StudioNeuS(NeuSSystem):
        def pretrain_gs(self):
            self.pretrain_step = train["gaussian_warmup"]
            super().pretrain_gs()

        def cos_similarity_loss(self, a, b):
            if payload["render"]["normal_loss"] == "upstream":
                return super().cos_similarity_loss(a, b)
            return _normal_loss(a, b)

    data_module = instant_nsr.datasets.make(settings.dataset.name, settings.dataset)
    system = StudioNeuS(settings)
    trainer = pl.Trainer(
        accelerator="gpu", devices=1, default_root_dir=str(destination), logger=False,
        enable_checkpointing=False, **OmegaConf.to_container(settings.trainer),
    )
    trainer.fit(system, datamodule=data_module)
    if trainer.global_step != train["steps"] or system.current_epoch_set != train["steps"]:
        raise RuntimeError("GSDF did not finish the requested joint optimization steps")
    OmegaConf.save(settings, destination / "settings.yaml", resolve=True)
    temporary = destination / "sdf.pt.tmp"
    torch.save(system.model.state_dict(), temporary)
    temporary.replace(destination / "sdf.pt")


def _mesh(payload, destination, output):
    import torch
    import trimesh

    import instant_nsr.models
    from instant_nsr.systems.utils import update_module_step
    from instant_nsr.utils.misc import load_config

    settings = load_config(destination / "settings.yaml")
    resolution = payload["export"]["mesh_resolution"]
    if resolution is not None:
        settings.model.geometry.isosurface.resolution = resolution
    model = instant_nsr.models.make(settings.model.name, settings.model).cuda()
    model.load_state_dict(torch.load(destination / "sdf.pt", map_location="cpu"))
    model.eval()
    update_module_step(model, 0, settings.trainer.max_steps)
    surface = model.export(settings.export)
    if not surface["v_pos"].isfinite().all() or len(surface["t_pos_idx"]) == 0:
        raise RuntimeError("GSDF extracted no finite surface triangles")
    color = surface.get("v_rgb")
    mesh = trimesh.Trimesh(
        vertices=surface["v_pos"].cpu().numpy(), faces=surface["t_pos_idx"].cpu().numpy(),
        vertex_colors=None if color is None else color.cpu().numpy(),
    )
    mesh.export(str(output))


if __name__ == "__main__":
    action, serialized, directory, mesh = sys.argv[1:]
    payload = json.loads(serialized)
    sys.path.insert(0, payload["data"]["source_root"])
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GSDF needs CUDA-enabled PyTorch and a visible CUDA device")
    torch.cuda.set_device(0)
    if action == "train":
        _train(payload, Path(directory))
    else:
        _mesh(payload, Path(directory), Path(mesh))
