"""Biểu đồ lịch sử đo thực tế và so sánh nhóm thí nghiệm."""
from pathlib import Path
import matplotlib.pyplot as plt


def plot_run(result, path):
    h, cfg = result["history"], result["cfg"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(h["epoch"], h["train_loss"], label="Train (eval mode)")
    axes[0].plot(h["epoch"], h["val_loss"], label="Validation")
    axes[0].set_ylabel("Loss")
    for key in ("val_acc", "val_macro_f1"):
        axes[1].plot(h["epoch"], h[key], label=key)
    axes[1].set_ylabel("Accuracy / macro-F1")
    axes[2].plot(h["epoch"], h["grad_norm"], label="Mean norm before clip")
    axes[2].plot(h["epoch"], h["grad_max"], alpha=.5, label="Max norm before clip")
    axes[2].set_ylabel("Gradient L2 norm")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.axvline(result["summary"]["best_epoch"], linestyle=":", color="gray", label="Best epoch")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    if not h["epoch"]:
        axes[0].text(.1,.5,"Stopped before first complete epoch",transform=axes[0].transAxes)
    fig.suptitle(f"{cfg['exp_id']}: {cfg['optimizer']}, lr={cfg['lr']}, batch={cfg['batch']}, "
                 f"loss={cfg['loss']}, init={cfg['init']}, precision={cfg['precision']}")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_compare(results, metric, path, title=""):
    fig, ax = plt.subplots(figsize=(10,5))
    for r in results:
        ax.plot(r["history"]["epoch"], r["history"][metric], label=r["cfg"]["exp_id"])
    ax.set(xlabel="Epoch", ylabel=metric, title=title or metric)
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
