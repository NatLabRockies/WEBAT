"""Pick correspondences for image pairs matched by filename frame number.

Previous/Next and closing the window save all points to one JSON file. Restart
with the same image paths and output file to restore saved and pending points.
"""

import glob
import json
import os
import tempfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button


def pair_images(img1_paths, img2_paths):
    def by_frame(paths):
        frames = {}
        for path in paths:
            path = os.fspath(path)
            frame = os.path.splitext(os.path.basename(path))[0].rsplit("_", 1)[-1]
            if not frame.isdigit():
                raise ValueError(f"Image filename must end in a frame number: {path}")
            frame = int(frame)
            if frame in frames:
                raise ValueError(f"Duplicate frame number {frame}: {path}")
            frames[frame] = path
        return frames

    left = by_frame(img1_paths)
    right = by_frame(img2_paths)
    if not left or not right:
        raise ValueError("Both image lists must contain at least one image")
    if left.keys() != right.keys():
        raise ValueError(
            f"Unmatched frames: image 1 only: {sorted(left.keys() - right.keys())}; "
            f"image 2 only: {sorted(right.keys() - left.keys())}"
        )
    return [(left[frame], right[frame]) for frame in sorted(left)]


class CorrespondenceGUI:
    def __init__(self, img1_path, img2_path, save_path="points.json"):
        if isinstance(img1_path, (str, os.PathLike)) and isinstance(
            img2_path, (str, os.PathLike)
        ):
            self.image_pairs = [(os.fspath(img1_path), os.fspath(img2_path))]
        elif isinstance(img1_path, (str, os.PathLike)) or isinstance(
            img2_path, (str, os.PathLike)
        ):
            raise ValueError("Provide two image paths or two lists of image paths")
        else:
            self.image_pairs = pair_images(img1_path, img2_path)
        self.save_path = save_path
        self.saved_pairs = self.load_points()
        self.pair_index = 0
        self.markers = []

        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(14, 7))
        self.fig.canvas.manager.set_window_title("Image Correspondence Picker")

        self.status_text = self.fig.suptitle(
            "",
            fontsize=12,
            fontweight="bold",
        )

        self.prev_button = Button(self.fig.add_axes([0.38, 0.02, 0.1, 0.05]), "Previous")
        self.next_button = Button(self.fig.add_axes([0.52, 0.02, 0.1, 0.05]), "Next")
        self.prev_button.on_clicked(self.previous_pair)
        self.next_button.on_clicked(self.next_pair)

        self.cid_click = self.fig.canvas.mpl_connect(
            "button_press_event", self.on_click
        )
        self.cid_key = self.fig.canvas.mpl_connect(
            "key_press_event", self.on_key
        )
        self.cid_close = self.fig.canvas.mpl_connect("close_event", self.on_close)

        self.show_pair(0)
        plt.tight_layout(rect=(0, 0.1, 1, 1))
        plt.show()

    def load_points(self):
        if not os.path.exists(self.save_path):
            return {}
        with open(self.save_path) as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("pairs"), list):
            raise ValueError(
                f"{self.save_path} is not a multi-image matches file. "
                "Choose a different output path to preserve the existing file."
            )
        pairs = {}
        for item in data["pairs"]:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid pair in {self.save_path}")
            image1, image2 = item.get("image1"), item.get("image2")
            pts1, pts2 = item.get("pts1"), item.get("pts2")
            pending = item.get("pending_pt1")
            if (
                not isinstance(image1, str)
                or not isinstance(image2, str)
                or not isinstance(pts1, list)
                or not isinstance(pts2, list)
                or len(pts1) != len(pts2)
                or any(not self.valid_point(pt) for pt in pts1 + pts2)
                or (pending is not None and not self.valid_point(pending))
                or (image1, image2) in pairs
            ):
                raise ValueError(f"Invalid or duplicate pair in {self.save_path}")
            pairs[(image1, image2)] = {
                "pts1": pts1 + ([pending] if pending is not None else []),
                "pts2": pts2,
            }
        return pairs

    @staticmethod
    def valid_point(point):
        return (
            isinstance(point, list)
            and len(point) == 2
            and all(
                isinstance(value, (int, float)) and np.isfinite(value)
                for value in point
            )
        )

    @staticmethod
    def read_image(path):
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def show_pair(self, index):
        path1, path2 = self.image_pairs[index]
        img1, img2 = self.read_image(path1), self.read_image(path2)
        self.pair_index = index
        self.img1, self.img2 = img1, img2
        points = self.saved_pairs.setdefault((path1, path2), {"pts1": [], "pts2": []})
        self.pts1, self.pts2 = points["pts1"], points["pts2"]
        self.markers = []
        for ax, image, path, title in (
            (self.ax1, img1, path1, "Image 1"),
            (self.ax2, img2, path2, "Image 2"),
        ):
            ax.clear()
            ax.imshow(image)
            ax.set_title(f"{title}: {os.path.basename(path)}")
        for idx, (x, y) in enumerate(self.pts1, 1):
            markers = self.draw_point(self.ax1, x, y, idx)
            if idx <= len(self.pts2):
                x2, y2 = self.pts2[idx - 1]
                markers.extend(self.draw_point(self.ax2, x2, y2, idx))
            self.markers.append(markers)
        if len(self.pts1) > len(self.pts2):
            instruction = f"Click corresponding Point #{len(self.pts1)} on Image 2"
        else:
            instruction = f"Click Image 1 for Point #{len(self.pts1) + 1}"
        self.status_text.set(
            text=f"Pair {index + 1}/{len(self.image_pairs)} | {instruction} "
            "| [u] Undo, [s] Save, [h] Homography",
            color="black",
        )
        self.fig.canvas.draw()

    def previous_pair(self, event):
        self.navigate(self.pair_index - 1)

    def next_pair(self, event):
        self.navigate(self.pair_index + 1)

    def navigate(self, index):
        if not 0 <= index < len(self.image_pairs):
            return
        try:
            self.write_points()
            self.show_pair(index)
        except (OSError, ValueError) as exc:
            self.status_text.set(text=str(exc), color="red")
            self.fig.canvas.draw()
            print(f"Could not change image pair: {exc}")

    def on_close(self, event):
        self.write_points()

    @staticmethod
    def draw_point(ax, x, y, idx):
        color = plt.cm.tab10((idx - 1) % 10)
        outline = ax.plot(
            x, y, "o", markersize=16, markerfacecolor="white",
            markeredgecolor="black", markeredgewidth=1.5,
        )[0]
        point = ax.plot(x, y, "o", color=color, markersize=8)[0]
        label = ax.annotate(
            str(idx),
            (x, y),
            xytext=(10, 10),
            textcoords="offset points",
            color="white",
            fontsize=10,
            fontweight="bold",
            bbox=dict(facecolor=color, alpha=0.7, pad=1, lw=0),
        )
        return [outline, point, label]

    def on_click(self, event):
        # Ignore clicks when zoom/pan toolbar tools are active
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and toolbar.mode != "":
            return
        if (
            event.inaxes not in (self.ax1, self.ax2)
            or event.xdata is None
            or event.ydata is None
        ):
            return

        x, y = event.xdata, event.ydata

        if len(self.pts1) == len(self.pts2):
            if event.inaxes == self.ax1:
                self.pts1.append([x, y])
                idx = len(self.pts1)
                self.markers.append(self.draw_point(self.ax1, x, y, idx))

                self.status_text.set(
                    text=f"Now click corresponding Point #{idx} on Image 2",
                    color="black",
                )
                self.fig.canvas.draw()
            else:
                self.status_text.set(
                    text="Please click on Image 1 first!", color="red"
                )
                self.fig.canvas.draw()

        elif len(self.pts1) > len(self.pts2):
            if event.inaxes == self.ax2:
                self.pts2.append([x, y])
                idx = len(self.pts2)
                self.markers[-1].extend(self.draw_point(self.ax2, x, y, idx))

                self.status_text.set(
                    text=f"Pair #{idx} added ({idx} total). Click Image 1 for next"
                    " pair | [u] Undo, [s] Save, [h] Homography",
                    color="black",
                )
                self.fig.canvas.draw()
            else:
                self.status_text.set(
                    text=f"Please click Point #{len(self.pts1)} on Image 2!",
                    color="red",
                )
                self.fig.canvas.draw()

    def on_key(self, event):
        if event.key == "u":
            self.undo()
        elif event.key == "s":
            self.save_points()
        elif event.key == "h":
            self.compute_and_preview_homography()

    def undo(self):
        if not self.markers:
            return

        for artist in self.markers.pop():
            artist.remove()

        if len(self.pts1) > len(self.pts2):
            self.pts1.pop()
        else:
            self.pts1.pop()
            self.pts2.pop()

        idx = len(self.pts1) + 1
        self.status_text.set(
            text=f"Undid last action. Click Image 1 for Point #{idx}", color="black"
        )
        self.fig.canvas.draw()

    def write_points(self):
        pairs = []
        for (image1, image2), points in self.saved_pairs.items():
            pts1, pts2 = points["pts1"], points["pts2"]
            if not pts1 and not pts2:
                continue
            item = {
                "image1": image1,
                "image2": image2,
                "pts1": pts1[:len(pts2)],
                "pts2": pts2,
            }
            if len(pts1) > len(pts2):
                item["pending_pt1"] = pts1[-1]
            pairs.append(item)

        directory = os.path.dirname(os.path.abspath(self.save_path))
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=directory, suffix=".tmp", delete=False
            ) as f:
                temp_path = f.name
                json.dump({"pairs": pairs}, f, indent=4)
            os.replace(temp_path, self.save_path)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def save_points(self):
        self.write_points()
        n = len(self.pts2)

        self.status_text.set(
            text=f"Saved all image pairs to '{self.save_path}'", color="green"
        )
        self.fig.canvas.draw()
        print(f"Saved {n} current point pairs and other saved pairs to {self.save_path}")

    def compute_and_preview_homography(self):
        n = min(len(self.pts1), len(self.pts2))
        if n < 4:
            self.status_text.set(
                text=f"Need at least 4 point pairs for homography (currently {n})",
                color="red",
            )
            self.fig.canvas.draw()
            return

        src_pts = np.array(self.pts1[:n], dtype=np.float32)
        dst_pts = np.array(self.pts2[:n], dtype=np.float32)

        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        print("\nComputed Homography Matrix (H):\n", H)

        h2, w2, _ = self.img2.shape
        warped_img1 = cv2.warpPerspective(self.img1, H, (w2, h2))

        overlay = cv2.addWeighted(warped_img1, 0.5, self.img2, 0.5, 0)

        fig_preview, ax_prev = plt.subplots(figsize=(8, 8))
        fig_preview.canvas.manager.set_window_title(
            "Homography Alignment Preview"
        )
        ax_prev.imshow(overlay)
        ax_prev.set_title("50/50 Overlay (Warped Image 1 + Image 2)")
        ax_prev.axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    frames_pair_dir = "camera_calibration/experiment_data/frames_pair"
    left_img = sorted(glob.glob(os.path.join(frames_pair_dir, "left_*.png")))
    middle_img = sorted(glob.glob(os.path.join(frames_pair_dir, "middle_*.png")))
    CorrespondenceGUI(left_img, middle_img, save_path="matches_by_frame.json")