def propose(state, rng):
    out = []
    n_arch = len(state.archive)
    unbroken = state.unbroken()
    if not unbroken:
        return out

    # Parse unbroken conclusions into targets
    order_pairs = []
    top1_feats = []
    sign_feats = []
    target_feats = set()

    for c in unbroken:
        for part in c.split():
            if part.startswith('order:'):
                feats = part.split(':')[1].split('>')
                f1, f2 = None, None
                for f in feats:
                    if f[0].isdigit():
                        if f1 is None:
                            f1 = int(f[0])
                        else:
                            f2 = int(f[0])
                if f1 is not None and f2 is not None:
                    order_pairs.append((f1, f2))
                    target_feats.update([f1, f2])
            elif part.startswith('top1:'):
                f = part.split(':')[1]
                if f[0].isdigit():
                    top1_feats.append(int(f[0]))
                    target_feats.add(int(f[0]))
            elif part.startswith('sign:'):
                s = part.split(':')[1]
                if s[0].isdigit():
                    sign_feats.append(int(s[0]))
                    target_feats.add(int(s[0]))

    if not target_feats:
        target_feats = set(range(state.d))

    def rf():
        return int(rng.choice(list(target_feats))) if target_feats else int(rng.integers(0, state.d))

    # Analyze history: find near-miss and successful programs with loss info
    near_misses = []
    successes = []
    for h in state.history[-80:]:
        if h.get('passed'):
            if h.get('flipped'):
                successes.append(h)
            else:
                near_misses.append(h)

    # Strategy 0: For order pairs, use carefully modulated scale_shape with decay
    for f1, f2 in order_pairs[:5]:
        # Gentle but systematic: shrink f1 slightly, boost f2 slightly
        for _ in range(2):
            f1_factor = rng.uniform(0.85, 0.93)
            f2_factor = rng.uniform(1.07, 1.15)
            prog = [
                {"op": "scale_shape", "feature": f1, "factor": f1_factor},
                {"op": "scale_shape", "feature": f2, "factor": f2_factor}
            ]
            parent = int(rng.integers(0, n_arch))
            out.append((parent, prog))

        # Also try zeroing a unit from f1 (reduces its contribution)
        unit = int(rng.integers(0, state.h))
        prog2 = [{"op": "zero_unit", "feature": f1, "unit": unit}]
        parent = int(rng.integers(0, n_arch))
        out.append((parent, prog2))

        # Try perturb_shape on f1 with small sigma (might change shape enough)
        prog3 = [{"op": "perturb_shape", "feature": f1, "sigma": rng.uniform(0.1, 0.2)}]
        parent = int(rng.integers(0, n_arch))
        out.append((parent, prog3))

    # Strategy 1: Amplify near-miss programs with targeted strengthening
    for h in near_misses[-10:]:
        prog = h['program']
        # Identify feature(s) involved
        feats_in_prog = set()
        for cmd in prog:
            if 'feature' in cmd:
                feats_in_prog.add(cmd['feature'])
        if not feats_in_prog:
            continue

        f = int(rng.choice(list(feats_in_prog)))
        for _ in range(3):
            new_prog = [dict(c) for c in prog]
            # Add a fresh command: scale_shape on the feature or zero a unit
            if rng.random() < 0.5:
                new_prog.append({"op": "scale_shape", "feature": f, "factor": rng.uniform(0.85, 0.95)})
            else:
                unit = int(rng.integers(0, state.h))
                new_prog.append({"op": "zero_unit", "feature": f, "unit": unit})
            if len(new_prog) > 3:
                new_prog = new_prog[:3]
            parent = int(rng.integers(0, n_arch))
            out.append((parent, new_prog))

    # Strategy 2: Lighter versions of successful flips to reduce loss but keep effect
    for h in successes[-8:]:
        prog = h['program']
        for _ in range(3):
            new_prog = [dict(c) for c in prog]
            # Try reducing magnitude of a random float parameter
            if new_prog:
                idx = int(rng.integers(0, len(new_prog)))
                cmd = new_prog[idx]
                for a in ['factor', 'delta', 'sigma']:
                    if a in cmd:
                        spec = state.ops[cmd['op']].get(a)
                        if spec and spec[0] == 'float':
                            if a == 'factor':
                                cur = cmd[a]
                                if cur > 1.0:
                                    cmd[a] = max(1.0, cur - rng.uniform(0.02, 0.1))
                                elif cur < 1.0:
                                    cmd[a] = min(1.0, cur + rng.uniform(0.02, 0.1))
                            elif a == 'delta':
                                cmd[a] = cmd[a] * rng.uniform(0.7, 0.9)
                            elif a == 'sigma':
                                cmd[a] = cmd[a] * rng.uniform(0.7, 0.9)
            parent = int(rng.integers(0, n_arch))
            out.append((parent, new_prog))

    # Strategy 3: Top1 - combine reductions and boosts
    for feat in top1_feats[:3]:
        others = [f for f in range(state.d) if f != feat]
        if not others:
            continue
        # Strong reduction, but not too extreme
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [{"op": "scale_shape", "feature": feat, "factor": rng.uniform(0.78, 0.88)}]))

        # Boost a random other
        o = int(rng.choice(others))
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [{"op": "scale_shape", "feature": o, "factor": rng.uniform(1.15, 1.3)}]))

        # Combine moderate changes on two others
        if len(others) > 1:
            o2 = int(rng.choice(others))
            while o2 == o:
                o2 = int(rng.choice(others))
            prog = [
                {"op": "scale_shape", "feature": feat, "factor": rng.uniform(0.9, 0.94)},
                {"op": "scale_shape", "feature": o, "factor": rng.uniform(1.05, 1.08)},
                {"op": "scale_shape", "feature": o2, "factor": rng.uniform(1.04, 1.07)}
            ]
            if len(prog) <= 3:
                parent = int(rng.integers(0, n_arch))
                out.append((parent, prog))

        # Try smooth on top feature to flatten it
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [{"op": "smooth", "feature": feat, "factor": rng.uniform(0.1, 0.25)}]))

    # Strategy 4: Sign flips - use combined approaches
    for feat in sign_feats[:3]:
        # Negate one or two output factors
        unit1 = int(rng.integers(0, state.h))
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [{"op": "scale_unit_output", "feature": feat, "unit": unit1, "factor": rng.uniform(-1.5, -0.5)}]))

        # Modify input scale to change sign locally
        unit2 = int(rng.integers(0, state.h))
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [{"op": "scale_unit_input", "feature": feat, "unit": unit2, "factor": rng.uniform(-0.8, -0.2)}]))

        # Try reinit with positive bias (could flip sign)
        unit3 = int(rng.integers(0, state.h))
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [{"op": "reinit_unit", "feature": feat, "unit": unit3}]))

        # Alternative: negate whole feature but with small scale (risky but cheap if works)
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [{"op": "scale_shape", "feature": feat, "factor": rng.uniform(-0.3, 0.0)}]))

    # Strategy 5: Unit-level perturbations on random features
    for _ in range(6):
        f = rf()
        unit = int(rng.integers(0, state.h))
        op = rng.choice(['zero_unit', 'scale_unit_output', 'scale_unit_input', 'shift_unit', 'scale_unit_output'])
        if op == 'zero_unit':
            cmd = {"op": op, "feature": f, "unit": unit}
        elif op == 'scale_unit_output':
            cmd = {"op": op, "feature": f, "unit": unit, "factor": rng.uniform(-1.0, -0.2) if rng.random() < 0.5 else rng.uniform(0.2, 1.0)}
        elif op == 'scale_unit_input':
            cmd = {"op": op, "feature": f, "unit": unit, "factor": rng.uniform(-1.0, 1.0)}
        else:
            cmd = {"op": op, "feature": f, "unit": unit, "delta": rng.uniform(-0.5, 0.5)}
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [cmd]))

    # Strategy 6: Shape-changing operations with moderate parameters
    for _ in range(4):
        f = rf()
        if rng.random() < 0.5:
            cmd = {"op": "smooth", "feature": f, "factor": rng.uniform(0.1, 0.4)}
        else:
            cmd = {"op": "sharpen", "feature": f, "factor": rng.uniform(1.1, 1.4)}
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [cmd]))

        # Also try perturb_shape with small sigma
        if rng.random() < 0.3:
            cmd2 = {"op": "perturb_shape", "feature": f, "sigma": rng.uniform(0.05, 0.2)}
            parent = int(rng.integers(0, n_arch))
            out.append((parent, [cmd2]))

    # Strategy 7: Activation changes (sometimes dramatic effect)
    for _ in range(4):
        f = rf()
        act = rng.choice(['tanh', 'relu', 'gelu', 'silu'])
        if rng.random() < 0.5:
            cmd = {"op": "set_feature_activation", "feature": f, "act": act}
        else:
            unit = int(rng.integers(0, state.h))
            cmd = {"op": "set_unit_activation", "feature": f, "unit": unit, "act": act}
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [cmd]))

    # Strategy 8: Bias shifts (might affect ordering slightly but could flip)
    for _ in range(2):
        parent = int(rng.integers(0, n_arch))
        out.append((parent, [{"op": "shift_bias", "delta": rng.uniform(-0.3, 0.3)}]))

    # Deduplicate and limit
    seen = set()
    unique = []
    for parent, prog in out:
        cmd_keys = []
        for c in prog:
            args = []
            for k in sorted(c.keys()):
                v = c[k]
                if isinstance(v, float):
                    v = round(v, 3)
                args.append((k, v))
            cmd_keys.append(tuple(args))
        key = (parent, tuple(sorted(cmd_keys)))
        if key not in seen and len(prog) <= 3:
            seen.add(key)
            unique.append((parent, prog))
        if len(unique) >= 45:
            break

    return unique
