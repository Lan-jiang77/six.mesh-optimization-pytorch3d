import os
import math
import urllib.request
from pathlib import Path

import torch
import imageio.v2 as imageio
import matplotlib.pyplot as plt

from pytorch3d.io import load_obj, save_obj
from pytorch3d.utils import ico_sphere
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    FoVPerspectiveCameras,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
    SoftSilhouetteShader,
    SoftPhongShader,
    PointLights,
    TexturesVertex,
    BlendParams,
    look_at_view_transform,
)
from pytorch3d.loss import (
    mesh_laplacian_smoothing,
    mesh_edge_loss,
    mesh_normal_consistency,
)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 256
N_VIEWS = 6
N_ITERS = 300

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)


def download_cow():
    obj_path = DATA_DIR / "cow.obj"
    if obj_path.exists():
        return obj_path

    url = "https://raw.githubusercontent.com/facebookresearch/pytorch3d/main/docs/tutorials/data/cow_mesh/cow.obj"
    urllib.request.urlretrieve(url, obj_path)
    return obj_path


def load_target_mesh():
    obj_path = download_cow()
    verts, faces, _ = load_obj(str(obj_path))
    verts = verts.to(DEVICE)
    faces = faces.verts_idx.to(DEVICE)

    verts = verts - verts.mean(0)
    verts = verts / verts.abs().max()

    textures = TexturesVertex(torch.ones_like(verts)[None])
    return Meshes(verts=[verts], faces=[faces], textures=textures)


def make_cameras(n_views):
    azim = torch.linspace(-180, 180, n_views + 1)[:-1]
    elev = torch.zeros(n_views)
    dist = torch.ones(n_views) * 2.7
    R, T = look_at_view_transform(dist=dist, elev=elev, azim=azim, device=DEVICE)
    return FoVPerspectiveCameras(device=DEVICE, R=R, T=T)


def make_silhouette_renderer():
    sigma = 1e-4
    raster_settings = RasterizationSettings(
        image_size=IMAGE_SIZE,
        blur_radius=math.log(1.0 / 1e-4 - 1.0) * sigma,
        faces_per_pixel=50,
    )
    blend_params = BlendParams(sigma=sigma, gamma=1e-4)
    return MeshRenderer(
        rasterizer=MeshRasterizer(raster_settings=raster_settings),
        shader=SoftSilhouetteShader(blend_params=blend_params),
    )


def save_frame(target, pred, step):
    target_img = target[0, ..., 3].detach().cpu()
    pred_img = pred[0, ..., 3].detach().cpu()

    fig = plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.title("Ground Truth Silhouette")
    plt.imshow(target_img, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title(f"Optimizing Epoch {step}")
    plt.imshow(pred_img, cmap="gray")
    plt.axis("off")

    path = OUT_DIR / f"frame_{step:03d}.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)
    return path


def optimize_shape():
    print("Device:", DEVICE)

    target_mesh = load_target_mesh()
    cameras = make_cameras(N_VIEWS)
    renderer = make_silhouette_renderer()

    with torch.no_grad():
        target_sil = renderer(target_mesh.extend(N_VIEWS), cameras=cameras)

    source_mesh = ico_sphere(4, DEVICE)
    verts = source_mesh.verts_packed()
    faces = source_mesh.faces_packed()

    deform_verts = torch.zeros_like(verts, requires_grad=True)
    optimizer = torch.optim.Adam([deform_verts], lr=0.05)

    frame_paths = []
    losses = []

    for i in range(N_ITERS):
        optimizer.zero_grad()

        new_verts = verts + deform_verts
        mesh = Meshes(
            verts=[new_verts],
            faces=[faces],
            textures=TexturesVertex(torch.ones_like(new_verts)[None]),
        )

        pred_sil = renderer(mesh.extend(N_VIEWS), cameras=cameras)

        loss_sil = ((pred_sil[..., 3] - target_sil[..., 3]) ** 2).mean()
        loss_lap = mesh_laplacian_smoothing(mesh, method="uniform")
        loss_edge = mesh_edge_loss(mesh)
        loss_normal = mesh_normal_consistency(mesh)

        loss = loss_sil + 0.08 * loss_lap + 0.8 * loss_edge + 0.02 * loss_normal

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if i % 25 == 0 or i == N_ITERS - 1:
            print(
                f"{i:03d}/{N_ITERS} | "
                f"total={loss.item():.4f} | "
                f"sil={loss_sil.item():.4f} | "
                f"lap={loss_lap.item():.4f} | "
                f"edge={loss_edge.item():.4f} | "
                f"normal={loss_normal.item():.4f}"
            )
            frame_paths.append(save_frame(target_sil, pred_sil, i))

    final_verts = verts + deform_verts.detach()
    final_mesh = Meshes(
        verts=[final_verts],
        faces=[faces],
        textures=TexturesVertex(torch.ones_like(final_verts)[None]),
    )

    save_obj(
        str(OUT_DIR / "final_mesh.obj"),
        verts=final_verts.detach().cpu(),
        faces=faces.detach().cpu(),
    )

    frames = [imageio.imread(p) for p in frame_paths]
    imageio.mimsave(OUT_DIR / "optimization.gif", frames, fps=4)

    plt.figure()
    plt.plot(losses)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Optimization Loss")
    plt.savefig(OUT_DIR / "loss_curve.png")
    plt.close()

    print("Done. Results saved in outputs/")
    return final_mesh, target_mesh, cameras


def optional_rgb_texture_fit(mesh, target_mesh, cameras):
    print("Running optional RGB texture fitting...")

    raster_settings = RasterizationSettings(
        image_size=IMAGE_SIZE,
        blur_radius=0.0,
        faces_per_pixel=1,
    )
    lights = PointLights(device=DEVICE, location=[[0.0, 0.0, -3.0]])

    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(raster_settings=raster_settings),
        shader=SoftPhongShader(device=DEVICE, lights=lights),
    )

    with torch.no_grad():
        target_rgb = renderer(target_mesh.extend(N_VIEWS), cameras=cameras)[..., :3]

    verts = mesh.verts_packed().detach()
    faces = mesh.faces_packed().detach()
    colors = torch.zeros((verts.shape[0], 3), device=DEVICE, requires_grad=True)

    optimizer = torch.optim.Adam([colors], lr=0.03)

    for i in range(150):
        optimizer.zero_grad()
        tex = TexturesVertex(torch.sigmoid(colors)[None])
        colored_mesh = Meshes(verts=[verts], faces=[faces], textures=tex)
        pred_rgb = renderer(colored_mesh.extend(N_VIEWS), cameras=cameras)[..., :3]
        loss = ((pred_rgb - target_rgb) ** 2).mean()
        loss.backward()
        optimizer.step()

        if i % 25 == 0 or i == 149:
            print(f"RGB {i:03d}/150 | loss={loss.item():.4f}")

    print("Optional RGB fitting done.")


if __name__ == "__main__":
    mesh, target_mesh, cameras = optimize_shape()

    # 选做内容：想运行就取消下一行注释
    # optional_rgb_texture_fit(mesh, target_mesh, cameras)