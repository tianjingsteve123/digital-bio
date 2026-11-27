/**
 * Least-squares superposition of one set of points onto another (Horn 1987, the quaternion
 * form of the Kabsch fit), and the two numbers trajectory analysis takes from it: the RMSD of a
 * frame to a reference and the RMSF of every atom about its mean position.
 *
 * All arrays are Float32Array(3 x nAtoms) in angstrom; `subset` lists the atoms the fit and the
 * RMSD use (the C-alpha atoms).
 */

export interface Fit {
  /** row-major 3 x 3 rotation applied to the mobile points after their centroid is removed */
  rotation: Float64Array;
  mobileCentre: [number, number, number];
  referenceCentre: [number, number, number];
}

function centroid(coords: Float32Array, subset: Int32Array): [number, number, number] {
  let [x, y, z] = [0, 0, 0];
  for (let k = 0; k < subset.length; k++) {
    const i = 3 * subset[k];
    x += coords[i];
    y += coords[i + 1];
    z += coords[i + 2];
  }
  const n = subset.length || 1;
  return [x / n, y / n, z / n];
}

/** The eigenvector of the largest eigenvalue of a symmetric 4 x 4 matrix (cyclic Jacobi rotations). */
function topEigenvector(matrix: number[][]): [number, number, number, number] {
  const a = matrix.map((row) => [...row]);
  const v: number[][] = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) off += a[p][q] * a[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < 4; p++) {
      for (let q = p + 1; q < 4; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < 4; k++) {
          const [akp, akq] = [a[k][p], a[k][q]];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < 4; k++) {
          const [apk, aqk] = [a[p][k], a[q][k]];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < 4; k++) {
          const [vkp, vkq] = [v[k][p], v[k][q]];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  let best = 0;
  for (let i = 1; i < 4; i++) if (a[i][i] > a[best][best]) best = i;
  return [v[0][best], v[1][best], v[2][best], v[3][best]];
}

/** The rigid motion that puts `mobile` onto `reference` with the smallest RMSD over `subset`. */
export function fit(mobile: Float32Array, reference: Float32Array, subset: Int32Array): Fit {
  const cm = centroid(mobile, subset);
  const cr = centroid(reference, subset);
  let [sxx, sxy, sxz, syx, syy, syz, szx, szy, szz] = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let k = 0; k < subset.length; k++) {
    const i = 3 * subset[k];
    const [mx, my, mz] = [mobile[i] - cm[0], mobile[i + 1] - cm[1], mobile[i + 2] - cm[2]];
    const [rx, ry, rz] = [reference[i] - cr[0], reference[i + 1] - cr[1], reference[i + 2] - cr[2]];
    sxx += mx * rx;
    sxy += mx * ry;
    sxz += mx * rz;
    syx += my * rx;
    syy += my * ry;
    syz += my * rz;
    szx += mz * rx;
    szy += mz * ry;
    szz += mz * rz;
  }
  const [w, x, y, z] = topEigenvector([
    [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
    [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
    [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
    [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
  ]);
  const rotation = Float64Array.from([
    w * w + x * x - y * y - z * z,
    2 * (x * y - w * z),
    2 * (x * z + w * y),
    2 * (x * y + w * z),
    w * w - x * x + y * y - z * z,
    2 * (y * z - w * x),
    2 * (x * z - w * y),
    2 * (y * z + w * x),
    w * w - x * x - y * y + z * z,
  ]);
  return { rotation, mobileCentre: cm, referenceCentre: cr };
}

/** Apply a fit to every atom of `coords`, in place. */
export function applyFit(coords: Float32Array, { rotation: r, mobileCentre: cm, referenceCentre: cr }: Fit): void {
  for (let i = 0; i < coords.length; i += 3) {
    const [x, y, z] = [coords[i] - cm[0], coords[i + 1] - cm[1], coords[i + 2] - cm[2]];
    coords[i] = r[0] * x + r[1] * y + r[2] * z + cr[0];
    coords[i + 1] = r[3] * x + r[4] * y + r[5] * z + cr[1];
    coords[i + 2] = r[6] * x + r[7] * y + r[8] * z + cr[2];
  }
}

/** Root-mean-square distance between two frames over `subset`, without any fit. */
export function rmsd(a: Float32Array, b: Float32Array, subset: Int32Array): number {
  if (!subset.length) return Number.NaN;
  let sum = 0;
  for (let k = 0; k < subset.length; k++) {
    const i = 3 * subset[k];
    sum += (a[i] - b[i]) ** 2 + (a[i + 1] - b[i + 1]) ** 2 + (a[i + 2] - b[i + 2]) ** 2;
  }
  return Math.sqrt(sum / subset.length);
}

/** Root-mean-square fluctuation of every atom of `subset` about its mean position over the frames (already superposed). */
export function rmsf(frames: Float32Array[], subset: Int32Array): number[] {
  const out: number[] = [];
  const n = frames.length;
  if (!n) return out;
  for (let k = 0; k < subset.length; k++) {
    const i = 3 * subset[k];
    let [mx, my, mz] = [0, 0, 0];
    for (const frame of frames) {
      mx += frame[i];
      my += frame[i + 1];
      mz += frame[i + 2];
    }
    mx /= n;
    my /= n;
    mz /= n;
    let sum = 0;
    for (const frame of frames) sum += (frame[i] - mx) ** 2 + (frame[i + 1] - my) ** 2 + (frame[i + 2] - mz) ** 2;
    out.push(Math.sqrt(sum / n));
  }
  return out;
}
