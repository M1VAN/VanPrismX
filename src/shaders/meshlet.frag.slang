struct VertexOutput {
    float4 position : SV_Position;
    float3 normal   : NORMAL;
    float2 uv       : TEXCOORD0;
    float3 color    : COLOR0;
};
    
[shader("fragment")]
float4 main(VertexOutput input) : SV_Target {
    // Simple directional lighting with ambient shading
    float3 lightDir = normalize(float3(0.577, 0.707, 0.408));
    float ndotl = max(dot(normalize(input.normal), lightDir), 0.0);
    float3 ambient = float3(0.2, 0.2, 0.25);
    float3 diffuse = input.color * (ndotl * 0.8 + ambient);

    return float4(diffuse, 1.0);
}
