// LTC Area Light technique, shader LTCAreaLight
/*$(ShaderResources)*/

/*
  Real-Time Polygonal-Light Shading with Linearly Transformed Cosines.
  Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt.
  ACM Transactions on Graphics (Proceedings of ACM SIGGRAPH 2016) 35(4), 2016.
  Project page: https://eheitzresearch.wordpress.com/415-2/

  Gigi implementation by Adam Badke, www.AdamBadke.com
*/


#include "GBuffer.hlsl"
#include "PBR.hlsl"

#define M_PI 3.14159265
#define M_INV_2PI 0.159154943f

#define LUT_SIZE 64.f
#define LUT_SCALE (LUT_SIZE - 1.f)/LUT_SIZE
#define LUT_BIAS 0.5f/LUT_SIZE

#define MATERIAL_F0 0.04f


float3 ScreenToWorld(uint2 pixelCoord, float depth, uint width, uint height)
{
	float2 ndc;
	ndc.x = (float(pixelCoord.x + 0.5f) / float(width)) * 2.0f - 1.0f;
	ndc.y = 1.0f - (float(pixelCoord.y + 0.5f) / float(height)) * 2.0f;

	float4 clipPos = float4(ndc, depth, 1.f);

	float4 worldPos = mul(clipPos, /*$(Variable:InvViewProjMtx)*/);
	worldPos /= worldPos.w;
	return worldPos.xyz;
}


// Software bilinear sampling of MIP0. Clamps to edges
float4 BilinearClampSample(Texture2D<float4> tex, float2 uv)
{
	uv = saturate(uv); // Clamp to [0,1]

	uint width, height;
	tex.GetDimensions(width, height);

	const float2 texSize = float2(width, height);

	// Map [0,1] -> texel space, treating uv as sampling at texel centers.
	// The -0.5 and clamp() mimic typical sampler behavior near edges.
	float2 coord = uv * texSize - 0.5f;
	coord = clamp(coord, 0.0f.xx, texSize - 1.f.xx);

	float2 base = floor(coord);
	float2 frac = coord - base;	// fractional part in [0,1)

	int2 i0 = int2(base);
	int2 i1 = min(i0 + 1, int2(width - 1, height - 1));

	// Fetch 4 neighboring texels (mip 0):
	float4 c00 = tex.Load(int3(i0.x, i0.y, 0));	// (x0, y0)
	float4 c10 = tex.Load(int3(i1.x, i0.y, 0));	// (x1, y0)
	float4 c01 = tex.Load(int3(i0.x, i1.y, 0));	// (x0, y1)
	float4 c11 = tex.Load(int3(i1.x, i1.y, 0));	// (x1, y1)

	// Bilinear interpolation:
	float4 c0 = lerp(c00, c10, frac.x);
	float4 c1 = lerp(c01, c11, frac.x);
	return lerp(c0, c1, frac.y);
}


float GetSignedDistanceToLightQuad(float3 worldPos, float3 lightQuad[4])
{
	// Define a plane using 3 points:
	const float3 p0 = lightQuad[0];	// BL
	const float3 p1 = lightQuad[1];	// BR
	const float3 p2 = lightQuad[2];	// TR

	const float3 planeNormal = normalize(cross(p1 - p0, p2 - p0));

	return dot(worldPos - p0, planeNormal); // Return the signed distance
}


// Integrate the contribution of a single spherical edge to the LTC / cosine form factor.
// v0 and v1 are unit-length directions (on the unit sphere) to two consecutive vertices
// of the clipped spherical polygon, expressed in local space.
// Note: As per https://advances.realtimerendering.com/s2016/s2016_ltc_rnd.pdf, acos is not an
// intrinsic and is approximated by most implementations. It is too inacurate for edge integration and
// will result in visual artifacts
float3 IntegrateEdge(float3 v0, float3 v1)
{
	const float cosTheta = dot(v0, v1);
	const float absCosTheta = abs(cosTheta);

	const float num = 0.8543985f + (0.4965155f + 0.0145206f * absCosTheta) * absCosTheta;
	const float denom = 3.4175940f + (4.1616724f + absCosTheta) * absCosTheta;
	const float thetaOverSinThetaApprox = num / denom; // Approximation of theta/sin(theta) for cosTheta >= 0

	const float cosTheta2 = cosTheta * cosTheta;
	const float3 v0CrossV1 = cross(v0, v1);

	if (cosTheta > 0.f)
	{
		return v0CrossV1 * thetaOverSinThetaApprox;
	}
	else 
	{
		const float fltEpsilon = 1e-7;
		return v0CrossV1 * (0.5f * rsqrt(max(1.f - cosTheta2, fltEpsilon)) - thetaOverSinThetaApprox);
	}
}

float3 ComputeAreaLightContribution(float3 N, float3 V, float3 worldPos, float3x3 MInv, float3 worldQuadVerts[4], bool doubleSided)
{
	// Early out if we're behind a single-sided area light:
	const float3 areaLightNormal = cross(worldQuadVerts[1] - worldQuadVerts[0], worldQuadVerts[3] - worldQuadVerts[0]);
	const bool isBehind = (dot(worldQuadVerts[0] - worldPos, areaLightNormal) > 0.0);
	if (isBehind && !doubleSided)
	{
		return float3(0.0f, 0.0f, 0.0f);
	}

	// Construct an orthonormal basis around N:
	float3 T1, T2;
	T1 = normalize(V - N * dot(V, N));
	T2 = cross(N, T1);

	// Rotate the area light in the (T1, T2, N) basis
	// Note: In HLSL, matrix construction arguments are used as rows
	MInv = mul(MInv, float3x3(T1, T2, N));

	// Construct a polygon at the origin, and project it onto the hemisphere:
	float3 L[4];
	L[0] = normalize(mul(MInv, worldQuadVerts[0] - worldPos));
	L[1] = normalize(mul(MInv, worldQuadVerts[1] - worldPos));
	L[2] = normalize(mul(MInv, worldQuadVerts[2] - worldPos));
	L[3] = normalize(mul(MInv, worldQuadVerts[3] - worldPos));

	// Integrate the polygon:
	float3 formFactorVec = 0.0;
	formFactorVec += IntegrateEdge(L[0], L[1]);
	formFactorVec += IntegrateEdge(L[1], L[2]);
	formFactorVec += IntegrateEdge(L[2], L[3]);
	formFactorVec += IntegrateEdge(L[3], L[0]);

 	// Compute the vector form factor of the polygon in the direction of N:
	const float formFactorMag = length(formFactorVec);
	float avgDirCosTheta = formFactorVec.z / formFactorMag;
	if (isBehind == false)
	{
		avgDirCosTheta = -avgDirCosTheta;
	}

	// Get the form factor scale to account for horizon clipping:
	float2 uv = float2(avgDirCosTheta * 0.5f + 0.5f, formFactorMag);
	uv = uv * LUT_SCALE + LUT_BIAS;
	const float scale = BilinearClampSample(LTCCoeffs, uv).w;

	// Return the polygon's outgoing radiance w.r.t solid angle:
	const float total = formFactorMag * scale;
	return float3(total, total, total);
}

/*$(_compute:csmain)*/(uint3 DTid : SV_DispatchThreadID)
{
	uint width, height;
	LightingTarget.GetDimensions(width, height);

	if (DTid.x >= width || DTid.y >= height)
	{
		return;
	}

	const float depth = Depth.Load(int3(DTid.xy, 0));
	if (depth == /*$(Variable:DepthClearValue)*/)
	{
		return;
	}

	// Pull light quad vertices from buffer.
	// Note, in Gigi, these are already in world space, and expanded to 6 vertices (2 triangles) so
	// we manually select the corner vertices of our quad.
	float3 lightQuad[4];
	lightQuad[0] = LightVertices[0].xyz; // BL
	lightQuad[1] = LightVertices[1].xyz; // BR
	lightQuad[2] = LightVertices[4].xyz; // TR
	lightQuad[3] = LightVertices[5].xyz; // TL

	const float3 worldPos = ScreenToWorld(DTid.xy, depth, width, height);

	// Early out if we're very close to the area light (quick hack to avoid precision issues and lack of emissive GBuffer)
	const float k_distanceThreshold = 0.0001f;
	const float distanceToQuad = abs(GetSignedDistanceToLightQuad(worldPos, lightQuad));
	if (distanceToQuad < k_distanceThreshold)
	{
		LightingTarget[DTid.xy].rgb = /*$(Variable:AreaLight_Color)*/ * /*$(Variable:AreaLight_Intensity)*/;
		return;
	}

	// Unpack the GBuffer:
	GBuffer gbuffer = DecodeGBuffer(Albedo_Roughness[DTid.xy], Normal_Metallic_AO[DTid.xy]);
	
	const float3 N = gbuffer.normal; // Already normalized
	const float3 V = normalize(/*$(Variable:CameraPos)*/ - worldPos); // Normalized point -> eye direction

	float2 LTCTexUVs = float2(gbuffer.roughness, sqrt(1.f - dot(N, V)));
	LTCTexUVs = (LTCTexUVs * LUT_SCALE) + LUT_BIAS;

	const float4 ltcMat = BilinearClampSample(LTCMatrix, LTCTexUVs);
	const float2 shadowedF90_SmithG = BilinearClampSample(LTCCoeffs, LTCTexUVs).xy;

	// Construct the inverse LTC matrix:
	// Note: In HLSL, matrix construction arguments are used as rows
	const float3x3 MInv = float3x3(
		float3(ltcMat.x,	0.f,	ltcMat.z),
		float3(0.f, 		1.f,	0.f),
		float3(ltcMat.y,	0.f, 	ltcMat.w)
	);

	const float3x3 identity = {float3(1.f,0.f,0.f), float3(0.f,1.f,0.f), float3(0.f,0.f,1.f)};

	// Integrate area light diffuse contribution:
	float3 diffuseContribution = ComputeAreaLightContribution(N, V, worldPos, identity, lightQuad, /*$(Variable:AreaLight_DoubleSided)*/);
	diffuseContribution *= gbuffer.albedo;

	// Integrate area light specular contribution:
	float3 specularContribution = ComputeAreaLightContribution(N, V, worldPos, MInv, lightQuad, /*$(Variable:AreaLight_DoubleSided)*/);

	// shadowedF90_SmithG.x: Precomputed shadowed F90 term (i.e. <= 1)
	// shadowedF90_SmithG.y: Precomputed Smith Geometric Attenuation Term G
	float3 F0 = float3(MATERIAL_F0, MATERIAL_F0, MATERIAL_F0);
	F0 = lerp(F0, gbuffer.albedo, gbuffer.metallic);
	specularContribution *= F0 * shadowedF90_SmithG.x + (1.f - F0) * shadowedF90_SmithG.y;
	
	const float3 radiance = /*$(Variable:AreaLight_Color)*/ * /*$(Variable:AreaLight_Intensity)*/;	

	LightingTarget[DTid.xy].rgb += (diffuseContribution + specularContribution) * radiance * gbuffer.ao;
}

/*
Shader Resources:
	Buffer LightVertices (as SRV)
	Texture Depth (as SRV)
	Texture Albedo_Roughness (as SRV)
	Texture Normal_Metallic_AO (as SRV)
	Texture LightingTarget (as UAV)
	Texture LTCMatrix (as SRV)
	Texture LTCCoeffs (as SRV)
*/