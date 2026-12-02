from __future__ import annotations

import os
import io
from typing import Optional, Tuple
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk, ImageOps


# =========================
# Utils (was utils.py)
# =========================

def clamp_array_uint8(array: np.ndarray) -> np.ndarray:
	"""Clamp a float or int array to [0,255] and return uint8."""
	array = np.clip(array, 0, 255)
	return array.astype(np.uint8)


def to_grayscale(image: np.ndarray) -> np.ndarray:
	"""Convert RGB/RGBA or grayscale image array to grayscale (H,W)."""
	if image.ndim == 2:
		return image
	if image.ndim == 3 and image.shape[2] >= 3:
		# Luminance weights (ITU-R BT.601)
		r = image[..., 0].astype(np.float32)
		g = image[..., 1].astype(np.float32)
		b = image[..., 2].astype(np.float32)
		gray = 0.299 * r + 0.587 * g + 0.114 * b
		return gray.astype(image.dtype)
	raise ValueError("Unsupported image shape for grayscale conversion")


def ensure_3ch(image: np.ndarray) -> np.ndarray:
	"""Ensure image has 3 channels (RGB). If grayscale, stack to RGB."""
	if image.ndim == 2:
		return np.stack([image, image, image], axis=-1)
	if image.ndim == 3 and image.shape[2] == 3:
		return image
	if image.ndim == 3 and image.shape[2] == 4:
		return image[..., :3]
	raise ValueError("Unsupported image shape for ensure_3ch")


def pad_image(image: np.ndarray, pad: Tuple[int, int]) -> np.ndarray:
	"""Pad image with edge values. pad=(pad_y, pad_x). Works for 2D or 3D."""
	py, px = pad
	if image.ndim == 2:
		return np.pad(image, ((py, py), (px, px)), mode="edge")
	elif image.ndim == 3:
		return np.pad(image, ((py, py), (px, px), (0, 0)), mode="edge")
	else:
		raise ValueError("Unsupported image shape for padding")


def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
	"""Manual convolution for 2D (grayscale) or 3D (RGB) images.

	- image: HxW or HxWxC array
	- kernel: kh x kw array (assumed odd sizes)
	"""
	if image.ndim not in (2, 3):
		raise ValueError("convolve2d supports 2D or 3D images only")

	kh, kw = kernel.shape
	assert kh % 2 == 1 and kw % 2 == 1, "Kernel must have odd dimensions"
	pad_y, pad_x = kh // 2, kw // 2

	img = image.astype(np.float32)
	ker = np.flipud(np.fliplr(kernel.astype(np.float32)))  # flip for convolution
	padded = pad_image(img, (pad_y, pad_x))

	if image.ndim == 2:
		H, W = image.shape
		out = np.zeros((H, W), dtype=np.float32)
		for y in range(H):
			for x in range(W):
				region = padded[y:y + kh, x:x + kw]
				out[y, x] = float(np.sum(region * ker))
		return out
	else:
		H, W, C = image.shape
		out = np.zeros((H, W, C), dtype=np.float32)
		for y in range(H):
			for x in range(W):
				region = padded[y:y + kh, x:x + kw, :]
				for c in range(C):
					out[y, x, c] = float(np.sum(region[:, :, c] * ker))
		return out


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
	"""Normalize array linearly to [0,255] as uint8 if values are outside range."""
	img = image.astype(np.float32)
	min_v = float(np.min(img))
	max_v = float(np.max(img))
	if max_v == min_v:
		return np.zeros_like(img, dtype=np.uint8)
	scaled = (img - min_v) * (255.0 / (max_v - min_v))
	return scaled.astype(np.uint8)


def nearest_neighbor_resize(image: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
	"""Resize using nearest neighbor interpolation (manual)."""
	if new_h <= 0 or new_w <= 0:
		raise ValueError("new_h and new_w must be positive")
	img = image
	H, W = img.shape[:2]
	ratio_y = H / new_h
	ratio_w = W / new_w
	if img.ndim == 2:
		out = np.zeros((new_h, new_w), dtype=img.dtype)
		for y in range(new_h):
			sy = int(min(round(y * ratio_y), H - 1))
			for x in range(new_w):
				sx = int(min(round(x * ratio_w), W - 1))
				out[y, x] = img[sy, sx]
		return out
	else:
		C = img.shape[2]
		out = np.zeros((new_h, new_w, C), dtype=img.dtype)
		for y in range(new_h):
			sy = int(min(round(y * ratio_y), H - 1))
			for x in range(new_w):
				sx = int(min(round(x * ratio_w), W - 1))
				out[y, x] = img[sy, sx]
		return out


def bilinear_resize(image: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
	"""Resize using bilinear interpolation (manual)."""
	if new_h <= 0 or new_w <= 0:
		raise ValueError("new_h and new_w must be positive")
	img = image.astype(np.float32)
	H, W = img.shape[:2]
	y_scale = (H - 1) / max(new_h - 1, 1)
	x_scale = (W - 1) / max(new_w - 1, 1)
	if img.ndim == 2:
		out = np.zeros((new_h, new_w), dtype=np.float32)
		for y in range(new_h):
			sy = y * y_scale
			y0 = int(np.floor(sy))
			y1 = min(y0 + 1, H - 1)
			dy = sy - y0
			for x in range(new_w):
				sx = x * x_scale
				x0 = int(np.floor(sx))
				x1 = min(x0 + 1, W - 1)
				dx = sx - x0
				v0 = (1 - dx) * img[y0, x0] + dx * img[y0, x1]
				v1 = (1 - dx) * img[y1, x0] + dx * img[y1, x1]
				out[y, x] = (1 - dy) * v0 + dy * v1
		return clamp_array_uint8(out)
	else:
		C = img.shape[2]
		out = np.zeros((new_h, new_w, C), dtype=np.float32)
		for y in range(new_h):
			sy = y * y_scale
			y0 = int(np.floor(sy))
			y1 = min(y0 + 1, H - 1)
			dy = sy - y0
			for x in range(new_w):
				sx = x * x_scale
				x0 = int(np.floor(sx))
				x1 = min(x0 + 1, W - 1)
				dx = sx - x0
				for c in range(C):
					v0 = (1 - dx) * img[y0, x0, c] + dx * img[y0, x1, c]
					v1 = (1 - dx) * img[y1, x0, c] + dx * img[y1, x1, c]
					out[y, x, c] = (1 - dy) * v0 + dy * v1
		return clamp_array_uint8(out)


# =========================
# Image operations (was image_operations.py)
# =========================

def image_negative(image: np.ndarray) -> np.ndarray:
	img = ensure_3ch(image).astype(np.float32)
	neg = 255.0 - img
	return clamp_array_uint8(neg)


def smoothing_average(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
	ks = max(1, kernel_size | 1)  # ensure odd
	kernel = np.ones((ks, ks), dtype=np.float32) / float(ks * ks)
	img = ensure_3ch(image)
	blur = convolve2d(img, kernel)
	return clamp_array_uint8(blur)


def sharpening(image: np.ndarray) -> np.ndarray:
	# Unsharp mask-like kernel
	kernel = np.array([[0, -1, 0],
						[-1, 5, -1],
						[0, -1, 0]], dtype=np.float32)
	img = ensure_3ch(image)
	sharp = convolve2d(img, kernel)
	return clamp_array_uint8(sharp)


def sobel_edge(image: np.ndarray) -> np.ndarray:
	gray = to_grayscale(ensure_3ch(image)).astype(np.float32)
	Kx = np.array([[-1, 0, 1],
				  [-2, 0, 2],
				  [-1, 0, 1]], dtype=np.float32)
	Ky = np.array([[-1, -2, -1],
				  [0, 0, 0],
				  [1, 2, 1]], dtype=np.float32)
	Gx = convolve2d(gray, Kx)
	Gy = convolve2d(gray, Ky)
	magnitude = np.sqrt(Gx ** 2 + Gy ** 2)
	return clamp_array_uint8(magnitude)


def global_threshold(image: np.ndarray, threshold: int = 128) -> np.ndarray:
	gray = to_grayscale(ensure_3ch(image)).astype(np.uint8)
	out = (gray >= threshold).astype(np.uint8) * 255
	return out


def log_transform(image: np.ndarray, c: float = 1.0) -> np.ndarray:
	img = ensure_3ch(image).astype(np.float32)
	# scale to [0,1]
	norm = img / 255.0
	res = c * np.log1p(norm)  # log(1 + x)
	res = res / np.max(res) if np.max(res) > 0 else res
	return clamp_array_uint8(res * 255.0)


def gamma_transform(image: np.ndarray, gamma: float = 1.0, c: float = 1.0) -> np.ndarray:
	img = ensure_3ch(image).astype(np.float32)
	norm = img / 255.0
	out = c * (norm ** max(gamma, 1e-8))
	out = np.clip(out, 0.0, 1.0)
	return clamp_array_uint8(out * 255.0)


def resize_image(image: np.ndarray, new_h: int, new_w: int, method: str = "nearest") -> np.ndarray:
	if method == "nearest":
		return nearest_neighbor_resize(image, new_h, new_w)
	elif method == "bilinear":
		return bilinear_resize(image, new_h, new_w)
	else:
		raise ValueError("Unknown resize method: " + str(method))


def grayscale_image(image: np.ndarray) -> np.ndarray:
	"""Convert to grayscale and return 3-channel RGB grayscale for display consistency."""
	gray = to_grayscale(ensure_3ch(image))
	if gray.ndim == 2:
		return np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
	return ensure_3ch(gray.astype(np.uint8))


# =========================
# Tkinter GUI (was main.py)
# =========================

class ImageProcessingApp(tk.Tk):
	def __init__(self) -> None:
		super().__init__()
		self.title("GUI-based Image Processing Toolkit")
		self.geometry("1200x750")
		self.minsize(1000, 650)

		# State
		self.original_pil: Optional[Image.Image] = None
		self.processed_pil: Optional[Image.Image] = None
		self.original_tk: Optional[ImageTk.PhotoImage] = None
		self.processed_tk: Optional[ImageTk.PhotoImage] = None

		self._build_ui()

	def _build_ui(self) -> None:
		# Top bar with developer info
		top = ttk.Frame(self)
		top.pack(side=tk.TOP, fill=tk.X)

		# Left side buttons
		btns = ttk.Frame(top)
		btns.pack(side=tk.LEFT, padx=10, pady=6)

		self._add_buttons(btns)

		# Right side developer card
		dev = ttk.Frame(top)
		dev.pack(side=tk.RIGHT, padx=10, pady=6)

		# Placeholder developer photo
		self.dev_photo_label = ttk.Label(dev)
		self.dev_photo_label.pack(side=tk.TOP)
		self._load_placeholder_photo()

		self.dev_name = ttk.Label(dev, text="Md. Ehasanul Haque Emu", font=("Segoe UI", 10, "bold"))
		self.dev_name.pack(side=tk.TOP)
		self.dev_id = ttk.Label(dev, text="0812220205101078", font=("Segoe UI", 9))
		self.dev_id.pack(side=tk.TOP)

		# Main panels
		main = ttk.Frame(self)
		main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

		left = ttk.Frame(main)
		left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
		right = ttk.Frame(main)
		right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

		self.left_canvas = tk.Canvas(left, bg="#222222")
		self.left_canvas.pack(fill=tk.BOTH, expand=True)
		self.right_canvas = tk.Canvas(right, bg="#222222")
		self.right_canvas.pack(fill=tk.BOTH, expand=True)

		# Bottom status/info
		bottom = ttk.Frame(self)
		bottom.pack(side=tk.BOTTOM, fill=tk.X)
		self.status_var = tk.StringVar(value="Load an image to begin...")
		status = ttk.Label(bottom, textvariable=self.status_var, anchor=tk.W)
		status.pack(side=tk.LEFT, padx=10, pady=4)

		# Menu bar
		menubar = tk.Menu(self)
		file_menu = tk.Menu(menubar, tearoff=0)
		file_menu.add_command(label="Open Image", command=self.open_image)
		file_menu.add_command(label="Save Processed", command=self.save_processed)
		file_menu.add_separator()
		file_menu.add_command(label="Exit", command=self.destroy)
		menubar.add_cascade(label="File", menu=file_menu)

		op_menu = tk.Menu(menubar, tearoff=0)
		op_menu.add_command(label="Negative", command=self.apply_negative)
		op_menu.add_command(label="Smoothing", command=self.apply_smoothing)
		op_menu.add_command(label="Sharpening", command=self.apply_sharpening)
		op_menu.add_command(label="Histogram", command=self.show_histogram)
		op_menu.add_command(label="Resize", command=self.apply_resize)
		op_menu.add_command(label="Threshold", command=self.apply_threshold)
		op_menu.add_command(label="Log Transform", command=self.apply_log_transform)
		op_menu.add_command(label="Gamma Transform", command=self.apply_gamma_transform)
		op_menu.add_command(label="Grayscale", command=self.apply_grayscale)
		menubar.add_cascade(label="Operations", menu=op_menu)

		self.config(menu=menubar)

	def _add_buttons(self, parent: ttk.Frame) -> None:
		btn_open = ttk.Button(parent, text="Open", command=self.open_image)
		btn_open.grid(row=0, column=0, padx=4, pady=2)
		btn_save = ttk.Button(parent, text="Save", command=self.save_processed)
		btn_save.grid(row=0, column=1, padx=4, pady=2)
		btn_hist = ttk.Button(parent, text="Histogram", command=self.show_histogram)
		btn_hist.grid(row=0, column=2, padx=4, pady=2)
		btn_clear = ttk.Button(parent, text="Clear", command=self.clear_processed)
		btn_clear.grid(row=0, column=3, padx=4, pady=2)

		row2 = 1
		ops = [
			("Negative", self.apply_negative),
			("Smooth", self.apply_smoothing),
			("Sharpen", self.apply_sharpening),
			("Resize", self.apply_resize),
			("Thresh", self.apply_threshold),
			("Log", self.apply_log_transform),
			("Gamma", self.apply_gamma_transform),
			("Gray", self.apply_grayscale),
			("Edge", self.apply_edge),

		]
		for i, (label, cmd) in enumerate(ops):
			btn = ttk.Button(parent, text=label, command=cmd)
			btn.grid(row=row2, column=i, padx=4, pady=2)

	def _load_placeholder_photo(self) -> None:
		# Try to load provided developer image; fallback to placeholder
		try:
			base_dir = os.path.dirname(os.path.abspath(__file__))
			photo_path = os.path.join(base_dir, "IMG_20250614_120738.jpg")
			if os.path.exists(photo_path):
				img = Image.open(photo_path).convert("RGB")
				img = ImageOps.fit(img, (100, 100), method=Image.NEAREST)
			else:
				img = Image.new("RGB", (100, 100), color=(180, 180, 200))
		except Exception:
			img = Image.new("RGB", (100, 100), color=(180, 180, 200))
		self.dev_photo = ImageTk.PhotoImage(img)
		self.dev_photo_label.configure(image=self.dev_photo)

	def open_image(self) -> None:
		path = filedialog.askopenfilename(title="Open Image", filetypes=[
			("Images", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff")
		])
		if not path:
			return
		try:
			pil = Image.open(path).convert("RGB")
			self.original_pil = pil
			self.processed_pil = None
			self.status_var.set(f"Loaded: {os.path.basename(path)} {pil.size[0]}x{pil.size[1]}")
			self._render_images()
		except Exception as e:
			messagebox.showerror("Error", str(e))

	def save_processed(self) -> None:
		if self.processed_pil is None:
			messagebox.showinfo("Info", "No processed image to save.")
			return
		path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[
			("PNG", "*.png"), ("JPEG", "*.jpg;*.jpeg"), ("BMP", "*.bmp")
		])
		if not path:
			return
		try:
			self.processed_pil.save(path)
			self.status_var.set(f"Saved: {os.path.basename(path)}")
		except Exception as e:
			messagebox.showerror("Error", str(e))

	def clear_processed(self) -> None:
		self.processed_pil = None
		self._render_images()
		self.status_var.set("Processed image cleared.")

	def _pil_to_tk(self, pil: Image.Image, max_w: int, max_h: int) -> ImageTk.PhotoImage:
		w, h = pil.size
		scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
		new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
		thumb = pil.resize((new_w, new_h), Image.NEAREST)
		return ImageTk.PhotoImage(thumb)

	def _render_images(self) -> None:
		self.left_canvas.delete("all")
		self.right_canvas.delete("all")
		lw = self.left_canvas.winfo_width() or 580
		lh = self.left_canvas.winfo_height() or 600
		rw = self.right_canvas.winfo_width() or 580
		rh = self.right_canvas.winfo_height() or 600
		if self.original_pil is not None:
			self.original_tk = self._pil_to_tk(self.original_pil, lw, lh)
			self.left_canvas.create_image(lw // 2, lh // 2, image=self.original_tk)
			self.left_canvas.create_text(8, 8, text="Original", fill="#ffffff", anchor=tk.NW)
		if self.processed_pil is not None:
			self.processed_tk = self._pil_to_tk(self.processed_pil, rw, rh)
			self.right_canvas.create_image(rw // 2, rh // 2, image=self.processed_tk)
			self.right_canvas.create_text(8, 8, text="Processed", fill="#ffffff", anchor=tk.NW)

	def _get_image_array(self) -> Optional[np.ndarray]:
		if self.original_pil is None:
			messagebox.showinfo("Info", "Please open an image first.")
			return None
		return np.array(self.original_pil)

	def _set_processed_from_array(self, arr: np.ndarray) -> None:
		self.processed_pil = Image.fromarray(arr)
		self._render_images()

	# Operations
	def apply_negative(self) -> None:
		arr = self._get_image_array()
		if arr is None:
			return
		res = image_negative(arr)
		self._set_processed_from_array(res)
		self.status_var.set("Applied: Negative")

	def apply_smoothing(self) -> None:
		arr = self._get_image_array()
		if arr is None:
			return
		ks = self._ask_int("Smoothing Kernel Size", "Enter odd kernel size", 3)
		if ks is None:
			return
		res = smoothing_average(arr, kernel_size=ks)
		self._set_processed_from_array(res)
		self.status_var.set(f"Applied: Smoothing (k={ks})")

	def apply_sharpening(self) -> None:
		arr = self._get_image_array()
		if arr is None:
			return
		res = sharpening(arr)
		self._set_processed_from_array(res)
		self.status_var.set("Applied: Sharpening")

	def apply_edge(self) -> None:
		# Removed: Sobel edge detection per request
		pass

	def apply_grayscale(self) -> None:
		arr = self._get_image_array()
		if arr is None:
			return
		res = grayscale_image(arr)
		self._set_processed_from_array(res)
		self.status_var.set("Applied: Grayscale")

	def apply_threshold(self) -> None:
		arr = self._get_image_array()
		if arr is None:
			return
		thr = self._ask_int("Global Threshold", "Enter threshold (0-255)", 128)
		if thr is None:
			return
		thr = int(max(0, min(255, thr)))
		res = global_threshold(arr, threshold=thr)
		self._set_processed_from_array(res)
		self.status_var.set(f"Applied: Threshold (t={thr})")

	def apply_log_transform(self) -> None:
		arr = self._get_image_array()
		if arr is None:
			return
		c = self._ask_float("Log Transform", "Enter constant c", 1.0)
		if c is None:
			return
		res = log_transform(arr, c=float(c))
		self._set_processed_from_array(res)
		self.status_var.set(f"Applied: Log Transform (c={c})")

	def apply_gamma_transform(self) -> None:
		arr = self._get_image_array()
		if arr is None:
			return
		gamma = self._ask_float("Gamma Transform", "Enter gamma (>0)", 1.0)
		if gamma is None:
			return
		c = self._ask_float("Gamma Transform", "Enter constant c", 1.0)
		if c is None:
			return
		res = gamma_transform(arr, gamma=float(gamma), c=float(c))
		self._set_processed_from_array(res)
		self.status_var.set(f"Applied: Gamma Transform (γ={gamma}, c={c})")

	def apply_resize(self) -> None:
		arr = self._get_image_array()
		if arr is None:
			return
		w = self._ask_int("Resize", "New width", max(1, (self.original_pil.size[0] if self.original_pil else 256)))
		h = self._ask_int("Resize", "New height", max(1, (self.original_pil.size[1] if self.original_pil else 256)))
		if w is None or h is None:
			return
		method = self._ask_choice("Resize Method", ["nearest", "bilinear"], default="nearest")
		if method is None:
			return
		res = resize_image(arr, new_h=int(h), new_w=int(w), method=method)
		self._set_processed_from_array(res)
		self.status_var.set(f"Applied: Resize to {w}x{h} ({method})")

	def apply_edge(self) -> None:
		arr = self._get_image_array()
		if arr is None:
			return
		res = sobel_edge(arr)
		res_rgb = ensure_3ch(res)
		self._set_processed_from_array(res_rgb)
		self.status_var.set("Applied: Edge Detection (Sobel)")
		
	def show_histogram(self) -> None:
		if self.original_pil is None:
			messagebox.showinfo("Info", "Please open an image first.")
			return
		try:
			import matplotlib
			matplotlib.use("Agg")
			from matplotlib.figure import Figure
			from matplotlib.backends.backend_agg import FigureCanvasAgg

			arr = np.array(self.original_pil.convert("L"))
			fig = Figure(figsize=(4, 3), dpi=100)
			ax = fig.add_subplot(111)
			ax.hist(arr.flatten(), bins=256, range=(0, 255), color="steelblue")
			ax.set_title("Histogram")
			ax.set_xlabel("Intensity")
			ax.set_ylabel("Frequency")

			canvas = FigureCanvasAgg(fig)
			buf = io.BytesIO()
			canvas.print_png(buf)
			buf.seek(0)
			himg = Image.open(buf)
			self.processed_pil = himg.convert("RGB")
			self._render_images()
			self.status_var.set("Displayed histogram on the right panel.")
		except Exception as e:
			messagebox.showerror("Error", str(e))

	# Helpers for simple prompts
	def _ask_int(self, title: str, prompt: str, default: int) -> Optional[int]:
		return self._ask_number(title, prompt, default, int)

	def _ask_float(self, title: str, prompt: str, default: float) -> Optional[float]:
		return self._ask_number(title, prompt, default, float)

	def _ask_choice(self, title: str, choices: list[str], default: str) -> Optional[str]:
		dlg = tk.Toplevel(self)
		dlg.title(title)
		var = tk.StringVar(value=default)
		frame = ttk.Frame(dlg, padding=10)
		frame.pack(fill=tk.BOTH, expand=True)
		combo = ttk.Combobox(frame, values=choices, textvariable=var, state="readonly")
		combo.pack(padx=6, pady=6)
		val: list[Optional[str]] = [None]
		def ok():
			val[0] = var.get()
			dlg.destroy()
		btn = ttk.Button(frame, text="OK", command=ok)
		btn.pack(pady=6)
		dlg.grab_set()
		self.wait_window(dlg)
		return val[0]

	def _ask_number(self, title: str, prompt: str, default, caster):
		dlg = tk.Toplevel(self)
		dlg.title(title)
		frame = ttk.Frame(dlg, padding=10)
		frame.pack(fill=tk.BOTH, expand=True)
		lbl = ttk.Label(frame, text=prompt)
		lbl.pack()
		entry = ttk.Entry(frame)
		entry.insert(0, str(default))
		entry.pack(padx=6, pady=6)
		val = [None]
		def ok():
			try:
				val[0] = caster(entry.get())
				dlg.destroy()
			except Exception:
				messagebox.showerror("Invalid Input", "Please enter a valid number.")
		btn = ttk.Button(frame, text="OK", command=ok)
		btn.pack(pady=6)
		dlg.grab_set()
		self.wait_window(dlg)
		return val[0]


if __name__ == "__main__":
	app = ImageProcessingApp()
	# Re-render canvases on resize
	def on_resize(_event):
		app._render_images()
	app.left_canvas.bind("<Configure>", on_resize)
	app.right_canvas.bind("<Configure>", on_resize)
	app.mainloop()


