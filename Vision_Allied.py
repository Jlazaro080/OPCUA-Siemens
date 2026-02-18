import argparse
import sys
from datetime import datetime
from pathlib import Path
import time

try:
	from vmbpy import VmbCameraError, VmbSystem
except Exception as exc:
	print("No se pudo importar vmbpy.")
	print("Instala Vimba X y luego instala el paquete Python con: pip install vmbpy")
	print(f"Detalle: {exc}")
	sys.exit(1)


def _safe_attr(obj, name, default=""):
	try:
		attr = getattr(obj, name)
		return attr() if callable(attr) else attr
	except Exception:
		return default


def list_cameras(vmb) -> list:
	cameras = vmb.get_all_cameras()
	if not cameras:
		print("No se detectaron cámaras Allied Vision.")
		return []

	print(f"Cámaras detectadas: {len(cameras)}")
	for idx, cam in enumerate(cameras, start=1):
		cam_id = _safe_attr(cam, "get_id", "")
		model = _safe_attr(cam, "get_model", "")
		name = _safe_attr(cam, "get_name", "")
		serial = _safe_attr(cam, "get_serial", "")
		interface_id = _safe_attr(cam, "get_interface_id", "")
		print(
			f"[{idx}] ID={cam_id} | Model={model} | Name={name} | "
			f"Serial={serial} | Interface={interface_id}"
		)
	return cameras


def select_camera(cameras, model: str | None, camera_id: str | None):
	if camera_id:
		for cam in cameras:
			if str(_safe_attr(cam, "get_id", "")).strip() == camera_id.strip():
				return cam
		raise RuntimeError(f"No se encontró una cámara con ID: {camera_id}")

	if model:
		needle = model.strip().lower()
		for cam in cameras:
			model_name = str(_safe_attr(cam, "get_model", "")).lower()
			name = str(_safe_attr(cam, "get_name", "")).lower()
			if needle in model_name or needle in name:
				return cam
		raise RuntimeError(f"No se encontró una cámara cuyo modelo/nombre contenga: {model}")

	return cameras[0] if cameras else None


def frame_to_array(frame):
	if hasattr(frame, "as_numpy_ndarray"):
		return frame.as_numpy_ndarray()
	if hasattr(frame, "as_opencv_image"):
		return frame.as_opencv_image()
	raise RuntimeError("No fue posible convertir el frame a ndarray")


def save_image(output_path: Path, image) -> None:
	try:
		import cv2
	except Exception:
		cv2 = None

	if cv2 is not None:
		ok = cv2.imwrite(str(output_path), image)
		if not ok:
			raise RuntimeError(f"No se pudo guardar imagen en {output_path}")
		return

	import numpy as np

	npy_path = output_path.with_suffix(".npy")
	np.save(str(npy_path), image)
	print(f"OpenCV no disponible. Se guardó matriz en: {npy_path}")


def get_cv2(required: bool = False):
	try:
		import cv2
		return cv2
	except Exception:
		if required:
			raise RuntimeError("Modo video requiere OpenCV. Instala con: pip install opencv-python")
		return None


def show_live_frame(cv2_module, window_name: str, image) -> bool:
	cv2_module.imshow(window_name, image)
	key = cv2_module.waitKey(1) & 0xFF
	return key in (27, ord("q"))


def apply_edge_detection(cv2_module, image, low_threshold: int, high_threshold: int, blur_ksize: int):
	if image is None:
		raise RuntimeError("Imagen vacía para detección de bordes")

	if len(getattr(image, "shape", [])) == 3 and image.shape[2] > 1:
		gray = cv2_module.cvtColor(image, cv2_module.COLOR_BGR2GRAY)
	elif len(getattr(image, "shape", [])) == 3 and image.shape[2] == 1:
		gray = image[:, :, 0]
	else:
		gray = image

	if blur_ksize > 1:
		if blur_ksize % 2 == 0:
			blur_ksize += 1
		gray = cv2_module.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

	edges = cv2_module.Canny(gray, low_threshold, high_threshold)
	return edges


def apply_circle_detection(
	cv2_module,
	image,
	dp: float,
	min_dist: float,
	param1: float,
	param2: float,
	min_radius: int,
	max_radius: int,
	blur_ksize: int,
	edge_ratio_threshold: float,
	max_circles: int,
):
	if image is None:
		raise RuntimeError("Imagen vacía para detección de círculos")

	if len(getattr(image, "shape", [])) == 3 and image.shape[2] > 1:
		gray = cv2_module.cvtColor(image, cv2_module.COLOR_BGR2GRAY)
		canvas = image.copy()
	elif len(getattr(image, "shape", [])) == 3 and image.shape[2] == 1:
		gray = image[:, :, 0]
		canvas = cv2_module.cvtColor(gray, cv2_module.COLOR_GRAY2BGR)
	else:
		gray = image
		canvas = cv2_module.cvtColor(gray, cv2_module.COLOR_GRAY2BGR)

	if blur_ksize > 1:
		if blur_ksize % 2 == 0:
			blur_ksize += 1
		gray = cv2_module.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

	circles = cv2_module.HoughCircles(
		gray,
		cv2_module.HOUGH_GRADIENT,
		dp=dp,
		minDist=min_dist,
		param1=param1,
		param2=param2,
		minRadius=min_radius,
		maxRadius=max_radius,
	)

	count = 0
	centers = []
	edges_for_validation = cv2_module.Canny(gray, threshold1=max(param1 * 0.5, 1), threshold2=max(param1, 2))
	if circles is not None:
		import numpy as np

		circles = circles[0]
		valid_circles = []
		for c in circles:
			x, y, r = int(round(c[0])), int(round(c[1])), int(round(c[2]))

			ring_mask = np.zeros_like(gray)
			ring_thickness = max(2, int(round(r * 0.08)))
			cv2_module.circle(ring_mask, (x, y), r, 255, ring_thickness)

			ring_pixels = cv2_module.countNonZero(ring_mask)
			if ring_pixels == 0:
				continue

			edge_on_ring = cv2_module.bitwise_and(edges_for_validation, edges_for_validation, mask=ring_mask)
			edge_pixels = cv2_module.countNonZero(edge_on_ring)
			edge_ratio = edge_pixels / ring_pixels

			if edge_ratio < edge_ratio_threshold:
				continue

			valid_circles.append((x, y, r, edge_ratio))

		valid_circles.sort(key=lambda item: item[3], reverse=True)
		if max_circles > 0:
			valid_circles = valid_circles[:max_circles]

		count = len(valid_circles)
		for x, y, r, _edge_ratio in valid_circles:
			centers.append((x, y))
			cv2_module.circle(canvas, (x, y), r, (0, 255, 0), 2)
			cv2_module.circle(canvas, (x, y), 2, (0, 0, 255), 3)

	return canvas, count, centers


def maybe_process_image(args, image):
	if not args.edges and not args.circles:
		return image, 0, []

	cv2_module = get_cv2(required=True)

	processed = image
	if args.edges:
		processed = apply_edge_detection(
			cv2_module,
			processed,
			low_threshold=args.edge_low,
			high_threshold=args.edge_high,
			blur_ksize=args.edge_blur,
		)

	circle_count = 0
	circle_centers = []
	if args.circles:
		processed, circle_count, circle_centers = apply_circle_detection(
			cv2_module,
			processed,
			dp=args.circle_dp,
			min_dist=args.circle_min_dist,
			param1=args.circle_param1,
			param2=args.circle_param2,
			min_radius=args.circle_min_radius,
			max_radius=args.circle_max_radius,
			blur_ksize=args.circle_blur,
			edge_ratio_threshold=args.circle_edge_ratio,
			max_circles=args.max_circles,
		)

	return processed, circle_count, circle_centers


def apply_circle_profile(args):
	if not args.circles or not args.circle_profile:
		return

	profiles = {
		"suave": {
			"circle_param2": 30.0,
			"circle_min_dist": 35.0,
			"circle_min_radius": 8,
			"circle_max_radius": 170,
			"circle_blur": 5,
			"circle_edge_ratio": 0.15,
		},
		"medio": {
			"circle_param2": 38.0,
			"circle_min_dist": 45.0,
			"circle_min_radius": 10,
			"circle_max_radius": 160,
			"circle_blur": 5,
			"circle_edge_ratio": 0.20,
		},
		"tres": {
			"circle_param2": 31.0,
			"circle_min_dist": 40.0,
			"circle_min_radius": 10,
			"circle_max_radius": 170,
			"circle_blur": 5,
			"circle_edge_ratio": 0.14,
		},
		"ajustado": {
			"circle_param2": 42.0,
			"circle_min_dist": 52.0,
			"circle_min_radius": 12,
			"circle_max_radius": 155,
			"circle_blur": 5,
			"circle_edge_ratio": 0.24,
		},
		"estricto": {
			"circle_param2": 48.0,
			"circle_min_dist": 60.0,
			"circle_min_radius": 14,
			"circle_max_radius": 150,
			"circle_blur": 7,
			"circle_edge_ratio": 0.30,
		},
	}

	profile_name = args.circle_profile.lower().strip()
	if profile_name not in profiles:
		raise ValueError(f"Perfil de círculos no válido: {args.circle_profile}")

	for key, value in profiles[profile_name].items():
		setattr(args, key, value)

	print(f"Perfil de círculos aplicado: {profile_name}")


def build_output_path(base_path: Path, frame_index: int, continuous: bool) -> Path:
	if not continuous:
		return base_path.resolve()
	return (base_path.parent / f"{base_path.stem}_{frame_index:06d}{base_path.suffix}").resolve()


def capture_single_frame(camera, timeout_ms: int):
	with camera:
		frame = camera.get_frame(timeout_ms=timeout_ms)
		return frame_to_array(frame)


def run_single(vmb, args) -> int:
	cameras = list_cameras(vmb)
	if not cameras:
		return 1

	camera = select_camera(cameras, args.model, args.id)
	if camera is None:
		print("No se pudo seleccionar cámara.")
		return 1

	cam_id = _safe_attr(camera, "get_id", "")
	model = _safe_attr(camera, "get_model", "")
	name = _safe_attr(camera, "get_name", "")
	print(f"Conectando a cámara: ID={cam_id} | Model={model} | Name={name}")

	try:
		image = capture_single_frame(camera, args.timeout_ms)
		image, circle_count, circle_centers = maybe_process_image(args, image)
	except VmbCameraError as exc:
		print(f"Error de cámara durante adquisición: {exc}")
		return 1
	except Exception as exc:
		print(f"Error inesperado durante adquisición: {exc}")
		return 1

	output_base = Path(args.output)
	output_path = build_output_path(output_base, frame_index=1, continuous=False)
	save_image(output_path, image)
	print(f"Captura correcta. Imagen guardada en: {output_path}")
	print(f"Resolución detectada: {getattr(image, 'shape', 'desconocida')}")
	if args.circles:
		print(f"Círculos detectados: {circle_count}")
		if circle_centers:
			print(f"Centros detectados: {circle_centers}")
	return 0


def run_continuous(vmb, args) -> int:
	output_base = Path(args.output)
	failure_count = 0
	frame_index = 0
	last_image = None
	print("Modo continuo activo. Presiona Ctrl+C para detener.")
	cv2_module = get_cv2(required=args.video)

	if args.video:
		print(f"Video en vivo activo. Ventana: {args.window_name}. Salir con Esc.")
	if args.edges:
		print(
			f"Detección de bordes activa (Canny): low={args.edge_low}, "
			f"high={args.edge_high}, blur={args.edge_blur}"
		)
	if args.circles:
		print(
			"Detección de círculos activa (Hough): "
			f"dp={args.circle_dp}, min_dist={args.circle_min_dist}, "
			f"param1={args.circle_param1}, param2={args.circle_param2}, "
			f"min_r={args.circle_min_radius}, max_r={args.circle_max_radius}, "
			f"blur={args.circle_blur}, edge_ratio={args.circle_edge_ratio}"
		)

	try:
		while True:
			if args.max_frames > 0 and frame_index >= args.max_frames:
				print(f"Límite de frames alcanzado: {args.max_frames}")
				return 0

			try:
				cameras = vmb.get_all_cameras()
				if not cameras:
					raise RuntimeError("No se detectan cámaras en este momento")

				camera = select_camera(cameras, args.model, args.id)
				if camera is None:
					raise RuntimeError("No se pudo seleccionar cámara")

				cam_id = _safe_attr(camera, "get_id", "")
				print(f"[{datetime.now()}] Cámara activa: {cam_id}")

				with camera:
					while True:
						if args.max_frames > 0 and frame_index >= args.max_frames:
							print(f"Límite de frames alcanzado: {args.max_frames}")
							return 0

						frame = camera.get_frame(timeout_ms=args.timeout_ms)
						image = frame_to_array(frame)
						image, circle_count, circle_centers = maybe_process_image(args, image)
						last_image = image
						frame_index += 1

						must_save_frame = (not args.video) or args.save_all_frames
						if must_save_frame:
							output_path = build_output_path(output_base, frame_index, continuous=True)
							save_image(output_path, image)
							msg = (
								f"[{datetime.now()}] Frame {frame_index} guardado en: {output_path} | "
								f"Shape={getattr(image, 'shape', 'desconocida')}"
							)
							if args.circles:
								msg += f" | Circulos={circle_count}"
								if circle_centers:
									msg += f" | Centros={circle_centers}"
							print(msg)

						if args.video and cv2_module is not None:
							must_exit = show_live_frame(cv2_module, args.window_name, image)
							if must_exit:
								if last_image is not None:
									final_output = output_base.resolve()
									save_image(final_output, last_image)
									print(f"Imagen final guardada en: {final_output}")
								print("Salida solicitada por teclado en ventana de video.")
								return 0

						failure_count = 0
						if args.interval_ms > 0:
							time.sleep(args.interval_ms / 1000.0)

			except KeyboardInterrupt:
				if args.video and last_image is not None:
					final_output = output_base.resolve()
					save_image(final_output, last_image)
					print(f"Imagen final guardada en: {final_output}")
				print("Detenido por usuario.")
				return 0
			except Exception as exc:
				failure_count += 1
				print(f"[{datetime.now()}] Fallo de captura/conexión: {exc}")
				if args.max_retries >= 0 and failure_count > args.max_retries:
					print("Se alcanzó el máximo de reintentos permitidos.")
					return 1
				print(f"Reintentando en {args.reconnect_ms} ms... (intento {failure_count})")
				time.sleep(max(args.reconnect_ms, 0) / 1000.0)
	finally:
		if args.video and cv2_module is not None:
			cv2_module.destroyAllWindows()


def main() -> int:
	parser = argparse.ArgumentParser(description="Comunicación con cámara Allied Vision (GC650C)")
	parser.add_argument("--model", default="GC650C", help="Modelo a buscar (por defecto: GC650C)")
	parser.add_argument("--id", default=None, help="ID exacto de cámara (prioridad sobre --model)")
	parser.add_argument("--list-only", action="store_true", help="Solo listar cámaras detectadas")
	parser.add_argument("--continuous", action="store_true", help="Captura continua con reconexión automática")
	parser.add_argument("--video", action="store_true", help="Muestra video en vivo (requiere OpenCV)")
	parser.add_argument("--save-all-frames", action="store_true", help="Con --video, guarda todas las frames además de mostrar")
	parser.add_argument("--window-name", default="Allied Vision Live", help="Nombre de ventana para --video")
	parser.add_argument("--edges", action="store_true", help="Aplica detección de bordes Canny")
	parser.add_argument("--edge-low", type=int, default=50, help="Umbral bajo para Canny")
	parser.add_argument("--edge-high", type=int, default=150, help="Umbral alto para Canny")
	parser.add_argument("--edge-blur", type=int, default=3, help="Kernel gaussiano previo (impar, 1 desactiva)")
	parser.add_argument("--circles", action="store_true", help="Aplica detección de círculos (HoughCircles)")
	parser.add_argument("--circle-profile", choices=["suave", "medio", "tres", "ajustado", "estricto"], default="ajustado", help="Perfil rápido de sensibilidad para círculos")
	parser.add_argument("--circle-dp", type=float, default=1.2, help="dp para HoughCircles")
	parser.add_argument("--circle-min-dist", type=float, default=45.0, help="Distancia mínima entre centros")
	parser.add_argument("--circle-param1", type=float, default=100.0, help="Param1 de HoughCircles")
	parser.add_argument("--circle-param2", type=float, default=38.0, help="Param2 de HoughCircles")
	parser.add_argument("--circle-min-radius", type=int, default=10, help="Radio mínimo de círculo")
	parser.add_argument("--circle-max-radius", type=int, default=160, help="Radio máximo (0 = automático)")
	parser.add_argument("--max-circles", type=int, default=0, help="Máximo de círculos reportados por frame (0 = sin límite)")
	parser.add_argument("--circle-blur", type=int, default=5, help="Blur gaussiano para círculos")
	parser.add_argument("--circle-edge-ratio", type=float, default=0.20, help="Mínima proporción de borde sobre el contorno")
	parser.add_argument("--timeout-ms", type=int, default=2000, help="Timeout de captura en ms")
	parser.add_argument("--interval-ms", type=int, default=100, help="Espera entre frames en modo continuo")
	parser.add_argument("--reconnect-ms", type=int, default=2000, help="Espera antes de reintentar reconexión")
	parser.add_argument("--max-retries", type=int, default=-1, help="Máximo reintentos en fallos (-1 = infinito)")
	parser.add_argument("--max-frames", type=int, default=0, help="Máximo de frames en continuo (0 = infinito)")
	parser.add_argument("--output", default="captura_gc650c.png", help="Ruta de imagen de salida")
	args = parser.parse_args()
	apply_circle_profile(args)

	print(f"[{datetime.now()}] Iniciando VmbSystem...")
	with VmbSystem.get_instance() as vmb:
		if args.list_only:
			_ = list_cameras(vmb)
			print("Listado completado.")
			return 0

		if args.video and not args.continuous:
			print("--video activa automáticamente modo continuo.")
			args.continuous = True

		if args.continuous:
			return run_continuous(vmb, args)

		return run_single(vmb, args)


if __name__ == "__main__":
	sys.exit(main())
