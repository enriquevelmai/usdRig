bool rxFailed = false;

vec3 rxEnvelope(vec3 preceding, vec3 full, float w)
{
    if (w <= 0.0) return preceding;
    if (w >= 1.0) return full;
    RX_PRECISE vec3 r = preceding + (full - preceding) * w;
    return r;
}

vec3 rxAffine(int f, vec3 p)
{
    RX_PRECISE vec3 r = vec3(p.x * RX_FR(f + 0) + p.y * RX_FR(f + 3) + p.z * RX_FR(f + 6) + RX_FR(f + 9),
                             p.x * RX_FR(f + 1) + p.y * RX_FR(f + 4) + p.z * RX_FR(f + 7) + RX_FR(f + 10),
                             p.x * RX_FR(f + 2) + p.y * RX_FR(f + 5) + p.z * RX_FR(f + 8) + RX_FR(f + 11));
    return r;
}

vec3 rxRadial(int r, float w, vec3 p)
{
    vec3 scale = vec3(RX_FR(r + 12), RX_FR(r + 13), RX_FR(r + 14));
    vec3 axis = vec3(RX_FR(r + 15), RX_FR(r + 16), RX_FR(r + 17));
    RX_PRECISE float angle = RX_FR(r + 18) * w;
    vec3 translation = vec3(RX_FR(r + 19), RX_FR(r + 20), RX_FR(r + 21));
    float along = RX_FR(r + 22);
    vec3 pivot = vec3(RX_FR(r + 23), RX_FR(r + 24), RX_FR(r + 25));
    bool smallAngle = RX_FR(r + 26) != 0.0;
    RX_PRECISE float h = 0.5 * angle;
    RX_PRECISE float qw = cos(h);
    RX_PRECISE float s = sin(h);
    RX_PRECISE float qx = axis.x * s, qy = axis.y * s, qz = axis.z * s;
    RX_PRECISE vec3 r0 = vec3(1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz), 2.0 * (qx * qz - qw * qy));
    RX_PRECISE vec3 r1 = vec3(2.0 * (qx * qy - qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qw * qx));
    RX_PRECISE vec3 r2 = vec3(2.0 * (qx * qz + qw * qy), 2.0 * (qy * qz - qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy));
    r0 *= 1.0 + (scale.x - 1.0) * w;
    r1 *= 1.0 + (scale.y - 1.0) * w;
    r2 *= 1.0 + (scale.z - 1.0) * w;
    RX_PRECISE vec3 t = translation * w;
    if (!smallAngle) {
        RX_PRECISE vec3 dp = pivot.x * r0 + pivot.y * r1 + pivot.z * r2;
        t = pivot - dp + axis * (along * w);
    }
    RX_PRECISE vec3 moved = p.x * r0 + p.y * r1 + p.z * r2 + t;
    return moved;
}

float rxSphereWeight(int r, int curve, int count, vec3 p)
{
    RX_PRECISE vec3 q = (p - vec3(RX_FR(r + 0), RX_FR(r + 1), RX_FR(r + 2))) - vec3(RX_FR(r + 3), RX_FR(r + 4), RX_FR(r + 5));
    RX_PRECISE vec3 local = vec3(q.x * RX_FR(r + 6) + q.y * RX_FR(r + 9) + q.z * RX_FR(r + 12),
                                 q.x * RX_FR(r + 7) + q.y * RX_FR(r + 10) + q.z * RX_FR(r + 13),
                                 q.x * RX_FR(r + 8) + q.y * RX_FR(r + 11) + q.z * RX_FR(r + 14));
    local = vec3(local.x / RX_FR(r + (local.x < 0.0 ? 18 : 15)),
                 local.y / RX_FR(r + (local.y < 0.0 ? 19 : 16)),
                 local.z / RX_FR(r + (local.z < 0.0 ? 20 : 17)));
    RX_PRECISE float away = sqrt(dot(local, local));
    float falloffMin = RX_FR(r + 21);
    float span = RX_FR(r + 22);
    RX_PRECISE float u = span == 0.0 ? (away < falloffMin ? 0.0 : 1.0) : clamp((away - falloffMin) / span, 0.0, 1.0);
    u = u + (1.0 - 2.0 * u) * RX_FR(r + 23);
    RX_PRECISE float w = 1.0 - u;
    if (count >= 2) {
        RX_PRECISE float x = clamp(w, 0.0, 1.0) * float(count - 1);
        int at = min(int(floor(x)), count - 2);
        float lo = RX_SF(curve + at);
        w = lo + (RX_SF(curve + at + 1) - lo) * (x - float(at));
    }
    return clamp(w * RX_FR(r + 24), 0.0, 1.0);
}

vec3 rxDeform(int i, vec3 entering)
{
    RX_PRECISE vec3 p = entering;
    float measured = 0.0;
    for (int o = 0; o < RX_OP_COUNT; ++o) {
        int e = o * 8;
        int kind = RX_OP(e + 0);
        int env = RX_OP(e + 1);
        int fb = RX_OP(e + 2);
        if (RX_FR(fb) == 0.0) continue;
        float w = env == -2 ? measured : env < 0 ? 1.0 : RX_SF(env + i);
        int a = RX_OP(e + 3);
        int b = RX_OP(e + 4);
        int c = RX_OP(e + 5);
        int d = RX_OP(e + 6);
        vec3 from = RX_OP(e + 7) != 0 ? entering : p;
        if (kind == 1) {
            if (w > 0.0) p = rxEnvelope(p, rxAffine(fb + 1, p), w);
        } else if (kind == 2) {
            if (w >= 1.0) p = rxAffine(fb + 1, p);
            else if (w > 0.0) p = rxRadial(fb + 1, w, p);
        } else if (kind == 3) {
            if (w <= 0.0) continue;
            RX_PRECISE vec3 sum = vec3(0.0);
            RX_PRECISE float total = 0.0;
            for (int k = 0; k < c; ++k) {
                float jw = RX_SF(b + i * c + k);
                if (jw == 0.0) continue;
                int m = fb + 1 + RX_SI(a + i * c + k) * 12;
                sum += rxAffine(m, from) * jw;
                total += jw;
            }
            RX_PRECISE vec3 full = from * (1.0 - total) + sum;
            p = rxEnvelope(p, full, w);
        } else if (kind == 4) {
            if (w <= 0.0) continue;
            int pivot = 0;
            float pivotWeight = -1.0;
            RX_PRECISE float total = 0.0;
            for (int k = 0; k < c; ++k) {
                float jw = RX_SF(b + i * c + k);
                if (pivotWeight < jw) { pivotWeight = jw; pivot = k; }
                total += jw;
            }
            RX_PRECISE vec4 real = vec4(0.0);
            RX_PRECISE vec4 dual = vec4(0.0);
            vec4 ref = vec4(0.0);
            bool haveRef = false;
            bool allRigid = true;
            RX_PRECISE float absSum = 0.0;
            RX_PRECISE float wSum = 0.0;
            RX_PRECISE mat3 stretch = mat3(0.0);
            for (int slot = -1; slot <= c; ++slot) {
                int index;
                RX_PRECISE float jw;
                if (slot == -1) {
                    index = RX_SI(a + i * c + pivot);
                    jw = RX_SF(b + i * c + pivot);
                } else if (slot < c) {
                    if (slot == pivot) continue;
                    index = RX_SI(a + i * c + slot);
                    jw = RX_SF(b + i * c + slot);
                } else {
                    index = d;
                    jw = 1.0 - total;
                }
                if (jw == 0.0) continue;
                int q = fb + 1 + index * 18;
                vec4 r = vec4(RX_FR(q + 0), RX_FR(q + 1), RX_FR(q + 2), RX_FR(q + 3));
                float sgn = 1.0;
                if (!haveRef) { ref = r; haveRef = true; }
                else if (dot(r, ref) < 0.0) sgn = -1.0;
                RX_PRECISE float sw = sgn * jw;
                real += r * sw;
                dual += vec4(RX_FR(q + 4), RX_FR(q + 5), RX_FR(q + 6), RX_FR(q + 7)) * sw;
                absSum += abs(jw);
                wSum += jw;
                if (RX_FR(q + 17) == 0.0) allRigid = false;
                stretch[0] += vec3(RX_FR(q + 8), RX_FR(q + 9), RX_FR(q + 10)) * jw;
                stretch[1] += vec3(RX_FR(q + 11), RX_FR(q + 12), RX_FR(q + 13)) * jw;
                stretch[2] += vec3(RX_FR(q + 14), RX_FR(q + 15), RX_FR(q + 16)) * jw;
            }
            RX_PRECISE float norm = sqrt(dot(real, real));
            RX_PRECISE float eps = 1e-9 * max(absSum, 1.0);
            if (!haveRef || !(norm > eps)) { rxFailed = true; continue; }
            real /= norm;
            dual /= norm;
            dual -= real * dot(real, dual);
            RX_PRECISE vec3 q3 = from;
            if (!allRigid) {
                if (!(abs(wSum) > eps)) { rxFailed = true; continue; }
                RX_PRECISE float k = 1.0 / wSum;
                q3 = (from.x * stretch[0] + from.y * stretch[1] + from.z * stretch[2]) * k;
            }
            vec3 u = real.yzw;
            RX_PRECISE vec3 cu = cross(u, q3);
            RX_PRECISE vec3 rotated = q3 + (cu * real.x + cross(u, cu)) * 2.0;
            vec3 dv = dual.yzw;
            RX_PRECISE vec3 t = (dv * real.x - u * dual.x + cross(u, dv)) * 2.0;
            RX_PRECISE vec3 full = rotated + t;
            p = rxEnvelope(p, full, w);
        } else if (kind == 5) {
            if (w <= 0.0) continue;
            RX_PRECISE vec3 delta = vec3(0.0);
            int end = RX_SI(a + i + 1);
            for (int n = RX_SI(a + i); n < end; ++n) {
                float s = RX_FR(fb + 1 + RX_SI(b + n));
                delta += vec3(RX_SF(c + 3 * n), RX_SF(c + 3 * n + 1), RX_SF(c + 3 * n + 2)) * s;
            }
            RX_PRECISE vec3 full = p + delta;
            p = rxEnvelope(p, full, w);
        } else if (kind == 6) {
            if (w <= 0.0) continue;
            RX_PRECISE vec3 delta = vec3(0.0);
            int end = RX_SI(a + i + 1);
            for (int n = RX_SI(a + i); n < end; ++n) {
                int dc = fb + 1 + 3 * RX_SI(b + n);
                delta += vec3(RX_FR(dc), RX_FR(dc + 1), RX_FR(dc + 2)) * RX_SF(c + n);
            }
            RX_PRECISE vec3 full = p + delta;
            p = rxEnvelope(p, full, w);
        } else if (kind == 7) {
            measured = rxSphereWeight(fb + 1, a, c, p);
        }
    }
    return p;
}
