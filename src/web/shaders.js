/**
 * MotionMind AI - Level 4: Custom GLSL Shaders
 * Provides a holographic Fresnel rim-lighting shader with animated energy pulse.
 */

import * as THREE from 'https://unpkg.com/three@0.160.0/build/three.module.js';

export const holographicVertexShader = `
  varying vec3 vNormal;
  varying vec3 vViewPosition;

  void main() {
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    vNormal = normalize(normalMatrix * normal);
    vViewPosition = -mvPosition.xyz;
    gl_Position = projectionMatrix * mvPosition;
  }
`;

export const holographicFragmentShader = `
  uniform vec3 uBaseColor;
  uniform vec3 uRimColor;
  uniform float uTime;
  uniform float uIntensity;

  varying vec3 vNormal;
  varying vec3 vViewPosition;

  void main() {
    vec3 normal = normalize(vNormal);
    vec3 viewDir = normalize(vViewPosition);

    // Fresnel rim lighting
    float fresnel = pow(1.0 - abs(dot(normal, viewDir)), 2.5);
    float pulse = 0.85 + 0.15 * sin(uTime * 3.0);

    vec3 finalColor = mix(uBaseColor, uRimColor, fresnel * uIntensity * pulse);
    gl_FragColor = vec4(finalColor, 0.92);
  }
`;

export function createHolographicMaterial(baseHex = 0x0f172a, rimHex = 0x00ffcc) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uBaseColor: { value: new THREE.Color(baseHex) },
      uRimColor: { value: new THREE.Color(rimHex) },
      uTime: { value: 0.0 },
      uIntensity: { value: 1.2 },
    },
    vertexShader: holographicVertexShader,
    fragmentShader: holographicFragmentShader,
    transparent: true,
  });
}
