shader_type canvas_item;
// Spectral state visualization shader for MDR-01 Godot 4 bridge (Track B).
// Expects Euler-Mascheroni debiased snr_db (pure AWGN ~0.0 dB, dropout ~-11.88 dB, locked carrier ~65 dB).

uniform int state_code : hint_range(0, 8) = 0;
uniform float snr_db : hint_range(-15.0, 75.0) = 0.0;
uniform float spectral_ent : hint_range(0.0, 1.0) = 1.0;
uniform float phase_coherence : hint_range(0.0, 1.0) = 0.0;
uniform float kurtosis : hint_range(0.0, 1500.0) = 3.245;
uniform float clipping_ratio : hint_range(0.0, 1.0) = 0.0;

vec3 state_palette(int code) {
	if (code == 1) return vec3(0.10, 0.90, 0.55); // T: locked green
	if (code == 2) return vec3(0.95, 0.45, 0.15); // F: integrity fail orange
	if (code == 3) return vec3(0.85, 0.30, 0.95); // B: collision violet
	if (code == 4) return vec3(0.25, 0.70, 0.95); // Q: weak sub-noise cyan
	if (code == 5) return vec3(0.95, 0.85, 0.25); // U: fading amber
	if (code == 6) return vec3(0.60, 0.40, 0.35); // D: degraded noise brown
	if (code == 7) return vec3(1.00, 0.15, 0.20); // S: saturated red
	if (code == 8) return vec3(1.00, 1.00, 1.00); // X: impulsive flash white
	return vec3(0.12, 0.16, 0.24);                // N: thermal floor slate
}

void fragment() {
	vec3 base = state_palette(state_code);
	float energy = clamp((snr_db + 12.0) / 77.0, 0.05, 1.0);
	float ripple = 0.5 + 0.5 * sin(UV.x * mix(6.0, 48.0, spectral_ent) + TIME * mix(1.0, 8.0, 1.0 - phase_coherence));
	float spike = step(10.0, kurtosis) * smoothstep(0.4, 0.5, abs(UV.y - 0.5));
	float clip_glow = step(0.02, clipping_ratio) * 0.25;
	vec3 color = base * mix(0.35, 1.15, energy * ripple) + vec3(spike * 0.4 + clip_glow);
	COLOR = vec4(clamp(color, 0.0, 1.0), 1.0);
}
