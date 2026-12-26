extends Node
## Godot 4 WebSocket telemetry client for the MDR-01 Chaos Receiver (Track B bridge).
## Connects to WS /ws/telemetry on 127.0.0.1:8780 and consumes flat JSON telemetry frames
## with Euler-Mascheroni debiased SNR (0.0 dB centered at thermal AWGN floor).

signal frame_received(payload: Dictionary)
signal state_changed(state_code_hex: String, state_label: String, payload: Dictionary)
signal connection_status_changed(connected: bool)

@export var ws_url: String = "ws://127.0.0.1:8780/ws/telemetry"
@export var spectral_material: ShaderMaterial

var _socket := WebSocketPeer.new()
var _connected: bool = false
var _last_state_code_hex: String = ""


func _ready() -> void:
	var err := _socket.connect_to_url(ws_url)
	if err != OK:
		push_warning("MDR-01 WebSocket connect failed (err=%d) for %s" % [err, ws_url])


func _process(_delta: float) -> void:
	_socket.poll()
	var state := _socket.get_ready_state()

	if state == WebSocketPeer.STATE_OPEN:
		if not _connected:
			_connected = true
			connection_status_changed.emit(true)
		while _socket.get_available_packet_count() > 0:
			var raw := _socket.get_packet().get_string_from_utf8()
			_handle_packet(raw)
	elif state == WebSocketPeer.STATE_CLOSED:
		if _connected:
			_connected = false
			connection_status_changed.emit(false)


func _handle_packet(raw_json: String) -> void:
	var parsed: Variant = JSON.parse_string(raw_json)
	if typeof(parsed) != TYPE_DICTIONARY:
		return
	var payload: Dictionary = parsed
	frame_received.emit(payload)

	var code_hex := str(payload.get("fde9_code", "0x00"))
	var label := str(payload.get("fde9_state", "N"))
	var code_int := code_hex.hex_to_int()

	if code_hex != _last_state_code_hex:
		_last_state_code_hex = code_hex
		state_changed.emit(code_hex, label, payload)

	if spectral_material != null:
		spectral_material.set_shader_parameter("state_code", code_int)
		spectral_material.set_shader_parameter("snr_db", float(payload.get("snr_db", 0.0)))
		spectral_material.set_shader_parameter("spectral_ent", float(payload.get("spectral_ent", 1.0)))
		spectral_material.set_shader_parameter("phase_coherence", float(payload.get("phase_coherence", 0.0)))
		spectral_material.set_shader_parameter("kurtosis", float(payload.get("kurtosis", 3.0)))
		spectral_material.set_shader_parameter("clipping_ratio", float(payload.get("clipping_ratio", 0.0)))
