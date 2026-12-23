// CUDA/PTX: `Texture*.SampleGrad` lowers to the CUDA `tex*Grad<T>` runtime
// built-ins, mirroring `SampleLevel`'s `tex*Lod<T>` lowering. The `-target ptx`
// lane compiles the emitted CUDA through NVRTC, so a wrong `tex*Grad` template
// or argument shape fails there; the `-target cuda` lane checks that the emitted
// source names the matching built-in for every texture shape.

//TEST:SIMPLE(filecheck=CHECK_CUDA): -stage compute -entry computeMain -target cuda
//TEST:SIMPLE(filecheck=CHECK_PTX): -stage compute -entry computeMain -target ptx

Texture1D<float4> tex1D;
Texture2D<float4> tex2D;
Texture3D<float4> tex3D;
TextureCube<float4> texCube;
Texture1DArray<float4> tex1DArray;
Texture2DArray<float4> tex2DArray;
TextureCubeArray<float4> texCubeArray;
Texture2D<float3> tex2DF3;
SamplerState samp;
Sampler2D combinedTex;

RWStructuredBuffer<float4> output;

[numthreads(1, 1, 1)]
void computeMain()
{
    output[0] =
        tex1D.SampleGrad(samp, 0.5f, 0.01f, 0.01f)
        + tex2D.SampleGrad(samp, float2(0.5f, 0.5f), float2(0.01f, 0.0f), float2(0.0f, 0.01f))
        + tex3D.SampleGrad(samp, float3(0.5f, 0.5f, 0.5f), float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f))
        + texCube.SampleGrad(samp, float3(0.5f, 0.5f, 1.0f), float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f))
        + tex1DArray.SampleGrad(samp, float2(0.5f, 0.0f), 0.01f, 0.01f)
        + tex2DArray.SampleGrad(samp, float3(0.5f, 0.5f, 0.0f), float2(0.01f, 0.0f), float2(0.0f, 0.01f))
        + texCubeArray.SampleGrad(samp, float4(0.5f, 0.5f, 1.0f, 0.0f), float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f))
        + float4(tex2DF3.SampleGrad(samp, float2(0.5f, 0.5f), float2(0.01f, 0.0f), float2(0.0f, 0.01f)), 1.0f)
        + combinedTex.SampleGrad(float2(0.25f, 0.25f), float2(0.01f, 0.0f), float2(0.0f, 0.01f));
}

// Every texture shape must lower to its matching `tex*Grad<T>` CUDA built-in.
//CHECK_CUDA-DAG: tex1DGrad
//CHECK_CUDA-DAG: tex2DGrad
//CHECK_CUDA-DAG: tex3DGrad
//CHECK_CUDA-DAG: texCubemapGrad
//CHECK_CUDA-DAG: tex1DLayeredGrad
//CHECK_CUDA-DAG: tex2DLayeredGrad
//CHECK_CUDA-DAG: texCubemapLayeredGrad
// 3-component texel results and 3D/cube gradients go through the float3<->float4 reshape.
//CHECK_CUDA-DAG: _slang_vector_reshape<float, 3, float, 4>
//CHECK_CUDA-DAG: _slang_vector_reshape<float, 4, float, 3>

// The gradients survive to the PTX texturing instruction, for cube shapes too.
//CHECK_PTX-DAG: tex.grad
//CHECK_PTX-DAG: tex.grad.cube
//CHECK_PTX-DAG: tex.grad.acube
