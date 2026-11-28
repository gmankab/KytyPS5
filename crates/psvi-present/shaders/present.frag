// Display-buffer conversion for the window image; ported from KytyPS5
// gpu_video_out_overlay.frag + gpu_video_out_hdr10_to_sdr.inc (GPL-2.0), non-ImGui path.
#version 450

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D source;
layout(push_constant) uniform AlphaControl {
	uint flags; // bit 0: premultiplied, 1: HDR target, 2: PQ source, 3: linear source, 4: opaque
};

vec3 LinearToSrgb(vec3 linear) {
	linear = clamp(linear, 0.0, 1.0);
	return mix(linear * 12.92, 1.055 * pow(linear, vec3(1.0 / 2.4)) - 0.055,
	           greaterThan(linear, vec3(0.0031308)));
}

vec3 LinearToPq(vec3 normalized) {
	vec3 powered = pow(clamp(normalized, 0.0, 1.0), vec3(2610.0 / 16384.0));
	return pow((3424.0 / 4096.0 + (2413.0 / 128.0) * powered) /
	               (1.0 + (2392.0 / 128.0) * powered), vec3(2523.0 / 32.0));
}

vec3 SdrToHdr10(vec3 rgb, bool source_linear) {
	rgb = clamp(rgb, 0.0, 1.0);
	vec3 linear = source_linear ? rgb :
	    mix(rgb / 12.92, pow((rgb + 0.055) / 1.055, vec3(2.4)),
	        greaterThan(rgb, vec3(0.04045)));
	const mat3 to_rec2020 = (250.0 / 10000.0) *
	    mat3(0.627404, 0.069097, 0.016391,
	         0.329283, 0.919540, 0.088013,
	         0.043313, 0.011362, 0.895595);
	return LinearToPq(to_rec2020 * linear);
}

vec3 Hdr10ToSdr(vec3 rgb, bool source_linear) {
	vec3 nits = clamp(rgb, 0.0, 10000.0);
	if (!source_linear) {
		rgb = clamp(rgb, 0.0, 1.0);
		vec3 powered = pow(rgb, vec3(32.0 / 2523.0));
		nits = 10000.0 * pow(max(powered - 3424.0 / 4096.0, 0.0) /
		                         (2413.0 / 128.0 - (2392.0 / 128.0) * powered),
		                     vec3(16384.0 / 2610.0));
	}
	const mat3 to_rec709 = (1.0 / 250.0) *
	    mat3(1.660491, -0.124550, -0.018151,
	         -0.587641, 1.132900, -0.100579,
	         -0.072850, -0.008349, 1.118730);
	vec3 linear = max(to_rec709 * nits, 0.0);
	const float knee = 0.75;
	const float span = 1.0 - knee;
	const float white = (10000.0 / 250.0 - knee) / span;
	float luma = dot(linear, vec3(0.2126, 0.7152, 0.0722));
	if (luma > knee) {
		float x = (luma - knee) / span;
		linear *= (knee + span * x * (1.0 + x / (white * white)) / (1.0 + x)) / luma;
	}
	return LinearToSrgb(linear);
}

void main() {
	const uint HDR_TARGET = 2u;
	const uint PQ_SOURCE = 4u;
	vec4 sampled = texture(source, uv);
	if ((flags & 16u) != 0u) {
		sampled.a = 1.0;
	}
	bool premultiplied = (flags & 1u) != 0u;
	bool source_linear = (flags & 8u) != 0u;
	uint conversion = flags & (HDR_TARGET | PQ_SOURCE);
	bool convert = conversion == HDR_TARGET || conversion == PQ_SOURCE || source_linear;
	if (convert && premultiplied) {
		sampled.rgb = sampled.a > 0.0 ? sampled.rgb / sampled.a : vec3(0.0);
	}
	if (conversion == HDR_TARGET) {
		sampled.rgb = SdrToHdr10(sampled.rgb, source_linear);
	} else if (conversion == PQ_SOURCE) {
		sampled.rgb = Hdr10ToSdr(sampled.rgb, source_linear);
	} else if (source_linear) {
		sampled.rgb = conversion == 0u ? LinearToSrgb(sampled.rgb)
		                               : LinearToPq(sampled.rgb * (1.0 / 10000.0));
	}
	if (!premultiplied || convert) {
		sampled.rgb *= sampled.a;
	}
	color = sampled;
}
