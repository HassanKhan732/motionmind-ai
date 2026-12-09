/**
 * MotionMind AI - Level 4: Procedural Rigged 3D Avatar
 * Builds a hierarchical bone-like 3D character (torso, head, eyes, jaw, arms)
 * driven by MediaPipe Pose, Face blendshapes, and Hand landmarks.
 */

import * as THREE from 'https://unpkg.com/three@0.160.0/build/three.module.js';

export class ProceduralAvatar {
  constructor(scene, customShaderMaterial = null) {
    this.root = new THREE.Group();
    this.root.position.set(0, -0.6, 0);

    const bodyMat = customShaderMaterial || new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      metalness: 0.75,
      roughness: 0.25,
      emissive: 0x002233,
    });

    const accentMat = new THREE.MeshStandardMaterial({
      color: 0x00ffcc,
      emissive: 0x00aa88,
      roughness: 0.2,
    });

    // Torso
    const torsoGeo = new THREE.CylinderGeometry(0.42, 0.32, 1.15, 16);
    this.torso = new THREE.Mesh(torsoGeo, bodyMat);
    this.torso.position.y = 0.55;
    this.root.add(this.torso);

    // Neck & Head Group
    this.headGroup = new THREE.Group();
    this.headGroup.position.set(0, 0.75, 0);
    this.torso.add(this.headGroup);

    const headGeo = new THREE.SphereGeometry(0.3, 24, 24);
    this.head = new THREE.Mesh(headGeo, bodyMat);
    this.headGroup.add(this.head);

    // Eyes (for blink blendshapes)
    const eyeGeo = new THREE.SphereGeometry(0.045, 12, 12);
    this.leftEye = new THREE.Mesh(eyeGeo, accentMat);
    this.leftEye.position.set(-0.11, 0.05, 0.26);
    this.rightEye = new THREE.Mesh(eyeGeo, accentMat);
    this.rightEye.position.set(0.11, 0.05, 0.26);
    this.headGroup.add(this.leftEye, this.rightEye);

    // Jaw / Mouth indicator
    const jawGeo = new THREE.BoxGeometry(0.14, 0.035, 0.05);
    this.jaw = new THREE.Mesh(jawGeo, accentMat);
    this.jaw.position.set(0, -0.12, 0.26);
    this.headGroup.add(this.jaw);

    // Articulated Arms
    this.leftArm = this._createArm(-1, bodyMat, accentMat);
    this.rightArm = this._createArm(1, bodyMat, accentMat);
    this.torso.add(this.leftArm.shoulder, this.rightArm.shoulder);

    scene.add(this.root);
  }

  _createArm(side, bodyMat, accentMat) {
    const shoulder = new THREE.Group();
    shoulder.position.set(side * 0.52, 0.45, 0);

    const upperArmGeo = new THREE.CylinderGeometry(0.08, 0.07, 0.55, 12);
    upperArmGeo.translate(0, -0.275, 0);
    const upperArm = new THREE.Mesh(upperArmGeo, bodyMat);
    shoulder.add(upperArm);

    const elbow = new THREE.Group();
    elbow.position.set(0, -0.55, 0);
    upperArm.add(elbow);

    const forearmGeo = new THREE.CylinderGeometry(0.065, 0.055, 0.5, 12);
    forearmGeo.translate(0, -0.25, 0);
    const forearm = new THREE.Mesh(forearmGeo, bodyMat);
    elbow.add(forearm);

    const handGeo = new THREE.SphereGeometry(0.09, 12, 12);
    const hand = new THREE.Mesh(handGeo, accentMat);
    hand.position.set(0, -0.52, 0);
    elbow.add(hand);

    return { shoulder, elbow, hand };
  }

  updateFromHolistic(data, lerpFactor = 0.18) {
    if (!data) return;

    // Head pose (pitch, yaw, roll)
    if (data.head_pose) {
      const { pitch = 0, yaw = 0, roll = 0 } = data.head_pose;
      this.headGroup.rotation.x += (pitch - this.headGroup.rotation.x) * lerpFactor;
      this.headGroup.rotation.y += (yaw - this.headGroup.rotation.y) * lerpFactor;
      this.headGroup.rotation.z += (roll - this.headGroup.rotation.z) * lerpFactor;
    }

    // Facial blendshapes (blink, jawOpen)
    if (data.blendshapes) {
      const blinkL = Math.max(0.1, 1.0 - (data.blendshapes.eyeBlinkLeft || 0));
      const blinkR = Math.max(0.1, 1.0 - (data.blendshapes.eyeBlinkRight || 0));
      this.leftEye.scale.y += (blinkL - this.leftEye.scale.y) * 0.35;
      this.rightEye.scale.y += (blinkR - this.rightEye.scale.y) * 0.35;

      const jawOpen = data.blendshapes.jawOpen || 0;
      this.jaw.scale.y += (1.0 + jawOpen * 2.5 - this.jaw.scale.y) * 0.3;
    }

    // Upper-body arm targets
    if (data.pose_ik) {
      const { left_shoulder_rot, right_shoulder_rot, left_elbow_rot, right_elbow_rot } = data.pose_ik;
      if (left_shoulder_rot) {
        this.leftArm.shoulder.rotation.z += (left_shoulder_rot.z - this.leftArm.shoulder.rotation.z) * lerpFactor;
        this.leftArm.shoulder.rotation.x += (left_shoulder_rot.x - this.leftArm.shoulder.rotation.x) * lerpFactor;
      }
      if (right_shoulder_rot) {
        this.rightArm.shoulder.rotation.z += (right_shoulder_rot.z - this.rightArm.shoulder.rotation.z) * lerpFactor;
        this.rightArm.shoulder.rotation.x += (right_shoulder_rot.x - this.rightArm.shoulder.rotation.x) * lerpFactor;
      }
      if (left_elbow_rot !== undefined) {
        this.leftArm.elbow.rotation.x += (left_elbow_rot - this.leftArm.elbow.rotation.x) * lerpFactor;
      }
      if (right_elbow_rot !== undefined) {
        this.rightArm.elbow.rotation.x += (right_elbow_rot - this.rightArm.elbow.rotation.x) * lerpFactor;
      }
    }
  }
}
