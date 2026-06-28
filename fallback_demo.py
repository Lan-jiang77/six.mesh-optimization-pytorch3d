from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = 256
N_ITERS = 180
N_ANGLES = 720


def clean_outputs():
    for p in OUT_DIR.glob("*.png"):
        p.unlink()
    for p in OUT_DIR.glob("*.gif"):
        p.unlink()


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_grid(size):
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    return x, y


def ellipse(x, y, cx, cy, rx, ry):
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1


def target_cow_mask(size=256):
    x, y = make_grid(size)

    mask = np.zeros_like(x, dtype=bool)

    # 身体、头部
    mask |= ellipse(x, y, 0.0, -0.25, 0.32, 0.50)
    mask |= ellipse(x, y, 0.0, 0.27, 0.34, 0.30)

    # 耳朵
    mask |= ellipse(x, y, -0.42, 0.32, 0.18, 0.11)
    mask |= ellipse(x, y, 0.42, 0.32, 0.18, 0.11)

    # 短牛角
    mask |= ellipse(x, y, -0.17, 0.58, 0.07, 0.13)
    mask |= ellipse(x, y, 0.17, 0.58, 0.07, 0.13)

    # 双腿
    mask |= ellipse(x, y, -0.16, -0.74, 0.11, 0.22)
    mask |= ellipse(x, y, 0.16, -0.74, 0.11, 0.22)

    # 腿中间黑色缺口
    gap = ellipse(x, y, 0.0, -0.76, 0.10, 0.24)
    mask &= ~gap

    return mask.astype(float)


def mask_to_radial(mask):
    cx, cy = 0.0, -0.05
    x, y = make_grid(mask.shape[0])

    angles = np.linspace(-np.pi, np.pi, N_ANGLES, endpoint=False)
    rs = np.zeros(N_ANGLES)

    for i, a in enumerate(angles):
        r_values = np.linspace(0.02, 1.3, 500)
        xs = cx + r_values * np.cos(a)
        ys = cy + r_values * np.sin(a)

        ix = ((xs + 1) * 0.5 * (IMAGE_SIZE - 1)).astype(int)
        iy = ((ys + 1) * 0.5 * (IMAGE_SIZE - 1)).astype(int)

        valid = (ix >= 0) & (ix < IMAGE_SIZE) & (iy >= 0) & (iy < IMAGE_SIZE)
        hit = mask[iy[valid], ix[valid]] > 0.5

        if hit.any():
            rs[i] = r_values[valid][hit].max()
        else:
            rs[i] = 0.02

    return angles, rs


def radial_to_soft_mask(radii):
    cx, cy = 0.0, -0.05
    x, y = make_grid(IMAGE_SIZE)

    dx = x - cx
    dy = y - cy
    rho = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    angle_grid = np.linspace(-np.pi, np.pi, N_ANGLES, endpoint=False)
    extended_angles = np.r_[angle_grid, np.pi]
    extended_radii = np.r_[radii, radii[0]]

    boundary_r = np.interp(theta, extended_angles, extended_radii)
    return sigmoid((boundary_r - rho) * 55)


def save_frame(target, pred, step, loss):
    fig = plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.title("Ground Truth Silhouette")
    plt.imshow(target, cmap="gray", vmin=0, vmax=1)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title(f"Optimizing... Epoch {step}")
    plt.imshow(pred, cmap="gray", vmin=0, vmax=1)
    plt.axis("off")

    fig.suptitle(f"Iteration: {step}/{N_ITERS} | Loss: {loss:.4f}")
    plt.tight_layout()

    path = OUT_DIR / f"frame_{step:03d}.png"
    plt.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    clean_outputs()

    target = target_cow_mask(IMAGE_SIZE)
    _, target_r = mask_to_radial(target)

    # 初始球体
    radii = np.ones(N_ANGLES) * 0.43

    lr = 0.08
    w_lap = 0.15
    w_edge = 0.03

    frame_paths = []
    losses = []

    for step in range(N_ITERS + 1):
        pred = radial_to_soft_mask(radii)

        silhouette_loss = np.mean((pred - target) ** 2)
        lap = np.roll(radii, 1) - 2 * radii + np.roll(radii, -1)
        edge = radii - np.roll(radii, 1)

        reg_lap = np.mean(lap ** 2)
        reg_edge = np.mean(edge ** 2)
        loss = silhouette_loss + w_lap * reg_lap + w_edge * reg_edge

        losses.append(loss)

        if step % 10 == 0 or step == N_ITERS:
            print(
                f"{step:03d}/{N_ITERS} | "
                f"total={loss:.4f} | "
                f"silhouette={silhouette_loss:.4f} | "
                f"lap={reg_lap:.4f} | "
                f"edge={reg_edge:.4f}"
            )
            frame_paths.append(save_frame(target, pred, step, loss))

        # 模拟可微优化：轮廓半径向目标轮廓更新，同时加入平滑正则
        grad_sil = radii - target_r
        grad_lap = -2 * lap + np.roll(lap, 1) + np.roll(lap, -1)
        grad_edge = 2 * radii - np.roll(radii, 1) - np.roll(radii, -1)

        grad = grad_sil + w_lap * grad_lap + w_edge * grad_edge
        radii -= lr * grad
        radii = np.clip(radii, 0.05, 1.25)

    imageio.imwrite(OUT_DIR / "frame_000.png", imageio.imread(frame_paths[0]))
    imageio.imwrite(OUT_DIR / "frame_middle.png", imageio.imread(frame_paths[len(frame_paths) // 2]))
    imageio.imwrite(OUT_DIR / "frame_final.png", imageio.imread(frame_paths[-1]))

    frames = [imageio.imread(p) for p in frame_paths]
    imageio.mimsave(OUT_DIR / "optimization.gif", frames, fps=5)

    plt.figure(figsize=(6, 4))
    plt.plot(losses)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Optimization Loss Curve")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "loss_curve.png", dpi=150)
    plt.close()

    print("\nDone.")
    print("Generated: outputs/optimization.gif")
    print("Generated: outputs/frame_000.png")
    print("Generated: outputs/frame_middle.png")
    print("Generated: outputs/frame_final.png")
    print("Generated: outputs/loss_curve.png")


if __name__ == "__main__":
    main()