/**
 * MotionMind AI - Level 4: Lightweight 3D Physics World
 * Simulates gravity, floor collision, restitution bounce, and hand-grab attraction.
 */

export class PhysicsBody {
  constructor(mesh, mass = 1.0, radius = 0.35, restitution = 0.72) {
    this.mesh = mesh;
    this.mass = mass;
    this.radius = radius;
    this.restitution = restitution;
    this.velocity = { x: 0, y: 0, z: 0 };
    this.isGrabbed = false;
  }
}

export class PhysicsWorld {
  constructor(floorY = -2.2, gravity = -9.8) {
    this.floorY = floorY;
    this.gravity = gravity;
    this.bodies = [];
  }

  addBody(body) {
    this.bodies.push(body);
  }

  step(dt, handPos = null, isPinching = false) {
    const clampedDt = Math.min(dt, 0.05);

    for (const b of this.bodies) {
      if (handPos && isPinching) {
        const dx = handPos.x - b.mesh.position.x;
        const dy = handPos.y - b.mesh.position.y;
        const dz = handPos.z - b.mesh.position.z;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);

        if (dist < 1.3 || b.isGrabbed) {
          b.isGrabbed = true;
          b.velocity.x = dx * 10.0;
          b.velocity.y = dy * 10.0;
          b.velocity.z = dz * 10.0;
        }
      } else {
        b.isGrabbed = false;
      }

      if (!b.isGrabbed) {
        b.velocity.y += this.gravity * clampedDt;
      }

      // Integrate position
      b.mesh.position.x += b.velocity.x * clampedDt;
      b.mesh.position.y += b.velocity.y * clampedDt;
      b.mesh.position.z += b.velocity.z * clampedDt;

      // Air damping
      b.velocity.x *= 0.985;
      b.velocity.z *= 0.985;

      // Floor collision
      const minY = this.floorY + b.radius;
      if (b.mesh.position.y < minY) {
        b.mesh.position.y = minY;
        b.velocity.y = -b.velocity.y * b.restitution;
        if (Math.abs(b.velocity.y) < 0.08) {
          b.velocity.y = 0;
        }
      }
    }
  }
}
