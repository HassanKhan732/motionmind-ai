/**
 * MotionMind AI - Level 4: Interactive Physics Objects
 * Spawns glowing 3D spheres that react to gravity and hand-pinch grabbing.
 */

import * as THREE from 'https://unpkg.com/three@0.160.0/build/three.module.js';
import { PhysicsBody } from './physics.js';

export function spawnPhysicsSpheres(scene, physicsWorld, count = 3) {
  const colors = [0x00ffcc, 0xa855f7, 0xfbbf24];
  const spheres = [];

  for (let i = 0; i < count; i++) {
    const radius = 0.28;
    const geo = new THREE.SphereGeometry(radius, 20, 20);
    const mat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      emissive: colors[i % colors.length],
      emissiveIntensity: 0.45,
      roughness: 0.2,
      metalness: 0.8,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set((i - 1) * 1.4, 1.5 + i * 0.4, 0.5);
    scene.add(mesh);

    const body = new PhysicsBody(mesh, 1.0, radius, 0.75);
    physicsWorld.addBody(body);
    spheres.push(body);
  }

  return spheres;
}
