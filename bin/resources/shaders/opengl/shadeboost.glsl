// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

//#version 420 // Keep it for editor detection

/*
** Contrast, saturation, brightness
** Code of this function is from TGM's shader pack
** http://irrlicht.sourceforge.net/phpBB2/viewtopic.php?t=21057
** TGM's author comment about the license (included in the previous link)
** "do with it, what you want! its total free!
** (but would be nice, if you say that you used my shaders  :wink: ) but not necessary"
*/

#ifdef FRAGMENT_SHADER

uniform vec4 params;

in vec4 PSin_p;
in vec2 PSin_t;
in vec4 PSin_c;

layout(binding = 0) uniform P_COL sampler2D TextureSampler;

layout(location = 0) out P_COL vec4 SV_Target0;

// For all settings: 1.0 = 100% 0.5=50% 1.5 = 150%
P_COL vec4 ContrastSaturationBrightness(P_COL vec4 color)
{
	P_COL float brt = params.x;
	P_COL float con = params.y;
	P_COL float sat = params.z;
	P_COL float gam = params.w;

	// Increase or decrease these values to adjust r, g and b color channels separately
	const P_COL float AvgLumR = 0.5;
	const P_COL float AvgLumG = 0.5;
	const P_COL float AvgLumB = 0.5;

	const P_COL vec3 LumCoeff = vec3(0.2125, 0.7154, 0.0721);

	P_COL vec3 AvgLumin = vec3(AvgLumR, AvgLumG, AvgLumB);
	P_COL vec3 brtColor = color.rgb * brt;
	P_COL float dot_intensity = dot(brtColor, LumCoeff);
	P_COL vec3 intensity = vec3(dot_intensity, dot_intensity, dot_intensity);
	P_COL vec3 satColor = mix(intensity, brtColor, sat);
	P_COL vec3 conColor = mix(AvgLumin, satColor, con);

	P_COL vec3 csb = conColor;
	csb = pow(csb, vec3(1.0 / gam));
	color.rgb = csb;

	return color;
}


void ps_main()
{
	P_COL vec4 c = texture(TextureSampler, PSin_t);
	SV_Target0 = ContrastSaturationBrightness(c);
}


#endif
