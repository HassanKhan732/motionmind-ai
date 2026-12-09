/**
 * MotionMind AI - Step 4 & 5: Hand-Controlled 3D Scene
 * Ingests live hand tracking telemetry via WebSocket and binds it to 3D cube with smooth lerping.
 */

import * as THREE from 'https://unpkg.com/three@0.160.0/build/three.module.js';
import { ProceduralAvatar } from './avatar.js';
import { createHolographicMaterial } from './shaders.js';
import { PhysicsWorld } from './physics.js';
import { spawnPhysicsSpheres } from './physics_objects.js';

// --- 1. Three.js Scene Setup ---
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0a0c14);

const camera = new THREE.PerspectiveCamera(
  60,
  window.innerWidth / window.innerHeight,
  0.1,
  1000
);
camera.position.set(0, 0, 5.5);

const canvas = document.getElementById('canvas-container');
const renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

// Lights
const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
scene.add(ambientLight);

const keyLight = new THREE.DirectionalLight(0x00ffcc, 2.0);
keyLight.position.set(5, 5, 5);
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0xa855f7, 1.5);
rimLight.position.set(-5, -3, 2);
scene.add(rimLight);

// Spatial Floor Grid
const gridHelper = new THREE.GridHelper(12, 24, 0x00ffcc, 0x1e293b);
gridHelper.position.y = -2.2;
scene.add(gridHelper);

// Level 4: Rigged 3D Avatar with Holographic Shader & Physics World
const holoMaterial = createHolographicMaterial(0x0f172a, 0x00ffcc);
const avatar = new ProceduralAvatar(scene, holoMaterial);
avatar.root.position.set(2.4, -0.8, -0.5);

const physicsWorld = new PhysicsWorld(-2.2, -9.8);
spawnPhysicsSpheres(scene, physicsWorld, 3);

// 3D Interactive Cube Mesh
const geometry = new THREE.BoxGeometry(1.6, 1.6, 1.6);
const material = new THREE.MeshStandardMaterial({
  color: 0x0f172a,
  metalness: 0.85,
  roughness: 0.25,
  emissive: 0x002b2b,
});
const cube = new THREE.Mesh(geometry, material);
scene.add(cube);

// Neon Wireframe Edges
const edges = new THREE.EdgesGeometry(geometry);
const edgesMaterial = new THREE.LineBasicMaterial({ color: 0x00ffcc, linewidth: 2 });
const wireframe = new THREE.LineSegments(edges, edgesMaterial);
cube.add(wireframe);

// 3D Orbiting Particle Aura
const particleCount = 200;
const particleGeometry = new THREE.BufferGeometry();
const particlePositions = new Float32Array(particleCount * 3);
for (let i = 0; i < particleCount; i++) {
  const theta = Math.random() * Math.PI * 2;
  const phi = Math.acos(2 * Math.random() - 1);
  const r = 2.2 + Math.random() * 0.8;
  particlePositions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
  particlePositions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
  particlePositions[i * 3 + 2] = r * Math.cos(phi);
}
particleGeometry.setAttribute('position', new THREE.BufferAttribute(particlePositions, 3));
const particleMaterial = new THREE.PointsMaterial({
  color: 0x00ffcc,
  size: 0.06,
  transparent: true,
  opacity: 0.75,
  blending: THREE.AdditiveBlending,
});
const particleCloud = new THREE.Points(particleGeometry, particleMaterial);
scene.add(particleCloud);

// --- 2. Live Telemetry State ---
export const handState = {
  isTracking: false,
  targetPos: { x: 0, y: 0, z: 0 },
  targetRot: { x: 0, y: 0, z: 0 },
  targetScale: 1.0,
  streamFps: 0.0,
  gesture: { name: 'None', confidence: 0.0, stable: false },
};

// UI Element References
const connDot = document.getElementById('conn-dot');
const connText = document.getElementById('conn-text');
const valStatus = document.getElementById('val-status');
const valPos = document.getElementById('val-pos');
const valRot = document.getElementById('val-rot');
const valScale = document.getElementById('val-scale');
const valFps = document.getElementById('val-fps');

// --- 3. WebSocket Ingestion Client ---
const WS_URL = 'ws://localhost:8765';
let socket = null;
let reconnectTimer = null;

function connectWebSocket() {
  socket = new WebSocket(WS_URL);

  socket.onopen = () => {
    console.log('[WebSocket] Connected to Python tracking backend.');
    connDot.className = 'status-dot connected';
    connText.textContent = 'WebSocket: Connected';
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
  };

  socket.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      handState.streamFps = data.fps || 0;
      valFps.textContent = handState.streamFps.toFixed(1);

      if (data.is_tracking && data.transform) {
        handState.isTracking = true;
        const t = data.transform;

        // Position targets
        handState.targetPos.x = t.position.x;
        handState.targetPos.y = t.position.y;
        handState.targetPos.z = t.position.z;

        // Rotation targets (in radians)
        handState.targetRot.x = t.rotation.x;
        handState.targetRot.y = t.rotation.y;
        handState.targetRot.z = t.rotation.z;

        // Pinch scale target
        handState.targetScale = t.scale;

        // Update UI HUD
        connDot.className = 'status-dot tracking';
        valStatus.textContent = 'Tracking Hand';
        valStatus.style.color = '#00ffcc';

        valPos.textContent = `(${t.position.x.toFixed(2)}, ${t.position.y.toFixed(2)}, ${t.position.z.toFixed(2)})`;
        valRot.textContent = `(${t.rotation.x.toFixed(2)}, ${t.rotation.y.toFixed(2)}, ${t.rotation.z.toFixed(2)})`;
        valScale.textContent = `${t.scale.toFixed(2)}x`;

        // Update gesture data if present
        if (data.gesture) {
          handState.gesture = data.gesture;
          const gEl = document.getElementById('val-gesture');
          if (gEl) {
            gEl.textContent = `${data.gesture.name} (${(data.gesture.confidence * 100).toFixed(0)}%)`;
            gEl.style.color = data.gesture.stable ? '#00ffcc' : '#f59e0b';
          }
          const actEl = document.getElementById('val-action');
          if (actEl) {
            actEl.textContent = data.gesture.action || (data.gesture.stable ? 'ACTIVE' : 'DEBOUNCING');
            actEl.style.color = data.gesture.stable ? '#a855f7' : '#94a3b8';
          }
        }
      } else {
        handState.isTracking = false;
        connDot.className = 'status-dot connected';
        valStatus.textContent = 'Searching...';
        valStatus.style.color = '#f59e0b';
        const actEl = document.getElementById('val-action');
        if (actEl) {
          actEl.textContent = 'IDLE';
          actEl.style.color = '#94a3b8';
        }
      }
    } catch (err) {
      console.error('[WebSocket] Failed to parse message:', err);
    }
  };

  socket.onclose = () => {
    connDot.className = 'status-dot';
    connText.textContent = 'WebSocket: Disconnected (Retrying...)';
    valStatus.textContent = 'Offline';
    valStatus.style.color = '#ef4444';
    handState.isTracking = false;

    // Retry connection every 2 seconds
    if (!reconnectTimer) {
      reconnectTimer = setTimeout(connectWebSocket, 2000);
    }
  };

  socket.onerror = () => {
    socket.close();
  };
}

// Start WebSocket connection
connectWebSocket();

// --- 4. Window Resize Handling ---
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
});

// --- 5. Fluid Animation Loop with Linear Interpolation (Lerp) ---
const LERP_FACTOR = 0.12;

function animate() {
  requestAnimationFrame(animate);

  if (handState.isTracking) {
    // 1. Move Cube (Translation with lerp)
    cube.position.x += (handState.targetPos.x - cube.position.x) * LERP_FACTOR;
    cube.position.y += (handState.targetPos.y - cube.position.y) * LERP_FACTOR;
    cube.position.z += (handState.targetPos.z - cube.position.z) * LERP_FACTOR;

    // 2. Rotate Cube (Orientation with lerp)
    cube.rotation.x += (handState.targetRot.x - cube.rotation.x) * LERP_FACTOR;
    cube.rotation.y += (handState.targetRot.y - cube.rotation.y) * LERP_FACTOR;
    cube.rotation.z += (handState.targetRot.z - cube.rotation.z) * LERP_FACTOR;

    // 3. Scale Cube (Pinch gesture with lerp)
    const currentScale = cube.scale.x;
    const newScale = currentScale + (handState.targetScale - currentScale) * LERP_FACTOR;
    cube.scale.set(newScale, newScale, newScale);

    // Dynamic gesture color response
    const gestureName = handState.gesture ? handState.gesture.name : "None";
    let themeColor = 0x00ffcc; // Default cyan
    let emissiveColor = 0x00332a;

    if (gestureName === "Peace" || gestureName === "Rock Horns") {
      themeColor = 0xc084fc; // Neon purple
      emissiveColor = 0x3b0764;
    } else if (gestureName === "Thumbs Up" || gestureName === "OK Sign") {
      themeColor = 0x10b981; // Emerald green
      emissiveColor = 0x064e3b;
    } else if (gestureName === "Fist" || gestureName === "Stop Sign") {
      themeColor = 0xef4444; // Crimson
      emissiveColor = 0x450a0a;
    } else if (gestureName.startsWith("PSL")) {
      themeColor = 0xfbbf24; // Warm amber/gold
      emissiveColor = 0x451a03;
    }

    material.emissive.setHex(emissiveColor);
    edgesMaterial.color.setHex(themeColor);
    particleMaterial.color.setHex(themeColor);
  } else {
    // Idle state: return cube gently toward center and rotate calmly
    cube.position.x += (0 - cube.position.x) * 0.04;
    cube.position.y += (0 - cube.position.y) * 0.04;
    cube.position.z += (0 - cube.position.z) * 0.04;

    cube.rotation.x += 0.005;
    cube.rotation.y += 0.008;

    const currentScale = cube.scale.x;
    const idleScale = currentScale + (1.0 - currentScale) * 0.05;
    cube.scale.set(idleScale, idleScale, idleScale);

    material.emissive.setHex(0x00111a);
    edgesMaterial.color.setHex(0x38bdf8);
    particleMaterial.color.setHex(0x00ffcc);
  }

  // Smoothly orbit background particle field
  particleCloud.rotation.y += 0.002;
  particleCloud.rotation.x += 0.001;
  particleCloud.position.copy(cube.position);

  // Level 4: Update shader time, physics world, and avatar
  holoMaterial.uniforms.uTime.value = performance.now() * 0.001;
  const isPinching = handState.gesture && handState.gesture.name === 'Pinch';
  physicsWorld.step(0.016, handState.isTracking ? cube.position : null, isPinching);
  if (handState.holistic) {
    avatar.updateFromHolistic(handState.holistic);
  } else if (handState.isTracking) {
    // Mirror hand movement onto the avatar's right arm & head when using hand-only tracker
    avatar.updateFromHolistic({
      head_pose: {
        pitch: handState.targetRot.x * 0.4,
        yaw: handState.targetRot.y * 0.6,
        roll: handState.targetRot.z * 0.3,
      },
      pose_ik: {
        right_shoulder_rot: {
          x: -0.6 + handState.targetPos.y * 0.35,
          z: 0.25 + handState.targetPos.x * 0.25,
        },
        right_elbow_rot: 0.9 + (handState.targetScale - 1.0) * 0.5,
      },
    });
  }

  renderer.render(scene, camera);
}

animate();
