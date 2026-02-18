import argparse
import json
import sys
from datetime import datetime
from typing import List, Tuple

from opcua import Client, ua


def parse_write_value(raw_value: str, value_type: str):
	value_type = value_type.lower()

	if value_type == "bool":
		return raw_value.strip().lower() in {"1", "true", "t", "yes", "y", "si", "sí"}
	if value_type == "int":
		return int(raw_value)
	if value_type == "float":
		return float(raw_value)
	if value_type == "string":
		return raw_value

	raise ValueError(f"Tipo no soportado: {value_type}")


def make_variant(value, value_type: str):
	value_type = value_type.lower()

	if value_type == "bool":
		return ua.Variant(value, ua.VariantType.Boolean)
	if value_type == "int":
		return ua.Variant(value, ua.VariantType.Int32)
	if value_type == "float":
		return ua.Variant(value, ua.VariantType.Float)
	if value_type == "string":
		return ua.Variant(value, ua.VariantType.String)

	raise ValueError(f"Tipo no soportado para escritura: {value_type}")


def find_nodes_by_browse_name(client: Client, text: str, max_depth: int = 8) -> List[Tuple[str, str, str]]:
	text_lower = text.lower()
	matches: List[Tuple[str, str, str]] = []
	visited = set()

	def walk(node, path: str, depth: int):
		if depth > max_depth:
			return

		nodeid_str = str(node.nodeid)
		if nodeid_str in visited:
			return
		visited.add(nodeid_str)

		try:
			browse_name = node.get_browse_name().Name
		except Exception:
			browse_name = "?"

		current_path = f"{path}/{browse_name}" if path else browse_name

		if text_lower in browse_name.lower():
			try:
				display_name = node.get_display_name().Text
			except Exception:
				display_name = browse_name
			matches.append((nodeid_str, browse_name, current_path if display_name == browse_name else f"{current_path} ({display_name})"))

		try:
			children = node.get_children()
		except Exception:
			children = []

		for child in children:
			walk(child, current_path, depth + 1)

	walk(client.get_objects_node(), "", 0)
	return matches


def main():
	parser = argparse.ArgumentParser(
		description="Prueba de comunicación OPC UA con PLC Siemens"
	)
	parser.add_argument(
		"--endpoint",
		required=True,
		help="Endpoint OPC UA. Ejemplo: opc.tcp://192.168.0.10:4840",
	)
	parser.add_argument(
		"--node",
		required=False,
		help='NodeId a leer/escribir. Ejemplo: ns=3;s="DB1"."temp"',
	)
	parser.add_argument(
		"--user",
		default=None,
		help="Usuario OPC UA (si el servidor requiere autenticación)",
	)
	parser.add_argument(
		"--password",
		default=None,
		help="Contraseña OPC UA",
	)
	parser.add_argument(
		"--timeout",
		type=float,
		default=5.0,
		help="Timeout en segundos para la conexión",
	)
	parser.add_argument(
		"--write",
		default=None,
		help="Valor a escribir (opcional). Si se usa, también indicar --type",
	)
	parser.add_argument(
		"--type",
		choices=["bool", "int", "float", "string"],
		default="string",
		help="Tipo del valor para --write",
	)
	parser.add_argument(
		"--find",
		default=None,
		help="Texto para buscar nodos por BrowseName (ejemplo: Estacion_OK)",
	)
	parser.add_argument(
		"--max-depth",
		type=int,
		default=8,
		help="Profundidad máxima de búsqueda para --find",
	)

	args = parser.parse_args()

	client = Client(args.endpoint, timeout=args.timeout)

	if args.user:
		client.set_user(args.user)
		client.set_password(args.password or "")

	try:
		print(f"[{datetime.now()}] Conectando a: {args.endpoint}")
		client.connect()
		print(f"[{datetime.now()}] ✅ Conexión OK")

		root = client.get_root_node()
		print(f"Root Node: {root}")

		ns_array = client.get_namespace_array()
		print("NamespaceArray:")
		print(json.dumps(ns_array, indent=2, ensure_ascii=False))

		if args.find:
			print(f"\nBuscando nodos que contengan: {args.find}")
			results = find_nodes_by_browse_name(client, args.find, max_depth=args.max_depth)

			if not results:
				print("No se encontraron nodos con ese texto")
			else:
				print(f"Coincidencias encontradas: {len(results)}")
				for nodeid_str, browse_name, full_path in results:
					print(f"- NodeId: {nodeid_str} | BrowseName: {browse_name} | Path: {full_path}")

				if not args.node:
					args.node = results[0][0]
					print(f"\nUsando primer NodeId encontrado para lectura: {args.node}")

		if args.node:
			node = client.get_node(args.node)
			value = node.get_value()
			data_value = node.get_data_value()

			print("\nLectura del nodo:")
			print(f"NodeId: {args.node}")
			print(f"Valor: {value}")
			print(f"DataValue: {data_value}")

			if args.write is not None:
				parsed_value = parse_write_value(args.write, args.type)
				variant = make_variant(parsed_value, args.type)
				node.set_value(variant)
				value_after = node.get_value()

				print("\nEscritura realizada:")
				print(f"Valor escrito ({args.type}): {parsed_value}")
				print(f"Valor leído después de escribir: {value_after}")
		elif args.write is not None:
			raise ValueError("Para usar --write debes indicar también --node")

		print("\n✅ Prueba OPC UA finalizada correctamente")
		return 0

	except Exception as exc:
		print(f"\n❌ Error en prueba OPC UA: {exc}")
		return 1

	finally:
		try:
			client.disconnect()
			print(f"[{datetime.now()}] Cliente desconectado")
		except Exception:
			pass


if __name__ == "__main__":
	sys.exit(main())
