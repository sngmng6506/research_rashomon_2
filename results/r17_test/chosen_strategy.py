def propose(state, rng):
    if not state.archive:
        return []

    out = []
    unbroken = state.unbroken()
    target_features = set()
    sign_targets = []
    top1_targets = set()
    order_targets = set()

    for c in unbroken:
        parts = c.split(':')
        if parts[0] == 'order':
            for f in parts[1].split('>'):
                f_int = int(f)
                target_features.add(f_int)
                order_targets.add(f_int)
        elif parts[0] == 'top1':
            f_int = int(parts[1])
            target_features.add(f_int)
            top1_targets.add(f_int)
        elif parts[0] == 'sign':
            f_int = int(parts[1].rstrip('+-'))
            sign_targets.append((f_int, parts[1][-1]))
            target_features.add(f_int)

    if not target_features:
        target_features = set(range(state.d))

    parent_pool = {0}
    for h in state.history:
        if h['passed'] and h['flipped'] and h.get('archive_index') is not None:
            parent_pool.add(h['archive_index'])
    recent = [i for i in range(max(1, len(state.archive)-8), len(state.archive))]
    parent_pool.update(recent)
    parent_pool = list(parent_pool)

    def make_program(feat, style, strength=1.0):
        prog = []
        if style == 'flip_sign':
            r = rng.random()
            if r < 0.5:
                factor = rng.uniform(-1.02, -0.98) * strength
                prog.append({"op": "scale_shape", "feature": feat, "factor": factor})
                if rng.random() < 0.5:
                    unit = rng.integers(0, state.h)
                    prog.append({"op": "scale_unit_output", "feature": feat, "unit": unit,
                                 "factor": rng.uniform(0.99, 1.01)})
            elif r < 0.8:
                prog.append({"op": "flip", "feature": feat})
                if rng.random() < 0.6:
                    prog.append({"op": "scale_shape", "feature": feat,
                                 "factor": rng.uniform(0.97, 1.03)})
            else:
                unit = rng.integers(0, state.h)
                prog.append({"op": "reinit_unit", "feature": feat, "unit": unit})
                prog.append({"op": "scale_shape", "feature": feat,
                             "factor": rng.uniform(-1.02, -0.98)})

        elif style == 'reorder':
            r = rng.random()
            if r < 0.4:
                factor = rng.uniform(0.95, 1.05) if rng.random() < 0.5 else rng.uniform(-1.05, -0.95)
                prog.append({"op": "scale_shape", "feature": feat, "factor": factor})
            elif r < 0.7:
                unit = rng.integers(0, state.h)
                prog.append({"op": "scale_unit_output", "feature": feat, "unit": unit,
                             "factor": rng.uniform(0.9, 1.1)})
            else:
                prog.append({"op": "flatten", "feature": feat})

        elif style == 'subtle':
            r = rng.random()
            if r < 0.4:
                prog.append({"op": "scale_shape", "feature": feat,
                             "factor": rng.uniform(0.98, 1.02)})
            elif r < 0.7:
                unit = rng.integers(0, state.h)
                prog.append({"op": "scale_unit_output", "feature": feat, "unit": unit,
                             "factor": rng.uniform(0.99, 1.01)})
            else:
                unit = rng.integers(0, state.h)
                prog.append({"op": "shift_unit", "feature": feat, "unit": unit,
                             "delta": rng.uniform(-0.05, 0.05)})

        elif style == 'unit_mix':
            unit = rng.integers(0, state.h)
            op = rng.choice(['scale_unit_input', 'scale_unit_output', 'set_unit_activation', 'shift_unit'])
            if op == 'scale_unit_input':
                prog.append({"op": op, "feature": feat, "unit": unit, "factor": rng.uniform(0.9, 1.1)})
            elif op == 'scale_unit_output':
                prog.append({"op": op, "feature": feat, "unit": unit, "factor": rng.uniform(0.9, 1.1)})
            elif op == 'set_unit_activation':
                prog.append({"op": op, "feature": feat, "unit": unit,
                             "act": rng.choice(['tanh', 'relu', 'gelu', 'silu'])})
            else:
                prog.append({"op": op, "feature": feat, "unit": unit, "delta": rng.uniform(-0.3, 0.3)})

        elif style == 'aggressive':
            r = rng.random()
            if r < 0.5:
                prog.append({"op": "scale_shape", "feature": feat,
                             "factor": rng.uniform(1.1, 1.3) if rng.random() < 0.5 else rng.uniform(-1.3, -1.1)})
            elif r < 0.8:
                prog.append({"op": "flip", "feature": feat})
            else:
                unit = rng.integers(0, state.h)
                prog.append({"op": "reinit_unit", "feature": feat, "unit": unit})
                prog.append({"op": "scale_shape", "feature": feat, "factor": rng.uniform(-1.2, -1.0)})

        elif style == 'combine':
            r = rng.random()
            if r < 0.5:
                prog.append({"op": "scale_shape", "feature": feat,
                             "factor": rng.uniform(0.95, 1.1) if rng.random() < 0.5 else rng.uniform(-1.1, -0.95)})
            else:
                prog.append({"op": "flatten", "feature": feat})

        return prog

    # Sign targets: use very mild flips with compensation
    for f, direction in sign_targets:
        for _ in range(5):
            parent = parent_pool[rng.integers(0, len(parent_pool))]
            unit = rng.integers(0, state.h)
            factor = rng.uniform(-1.05, -0.95) if rng.random() < 0.7 else rng.uniform(0.95, 1.05)
            prog = [{"op": "scale_unit_output", "feature": f, "unit": unit, "factor": factor}]
            if rng.random() < 0.4:
                unit2 = rng.integers(0, state.h)
                prog.append({"op": "scale_unit_output", "feature": f, "unit": unit2,
                             "factor": rng.uniform(0.98, 1.02)})
            if len(prog) < 3 and rng.random() < 0.3:
                prog.append({"op": "scale_shape", "feature": f, "factor": rng.uniform(0.99, 1.01)})
            out.append((parent, prog))

    # Order/top1: systematic pair scaling with mild magnitudes
    target_list = list(top1_targets | order_targets)
    if len(target_list) >= 2:
        for _ in range(12):
            parent = parent_pool[rng.integers(0, len(parent_pool))]
            idx = rng.choice(len(target_list), size=2, replace=False)
            f1, f2 = target_list[idx[0]], target_list[idx[1]]
            if rng.random() < 0.5:
                up_f, down_f = f1, f2
            else:
                up_f, down_f = f2, f1
            up_factor = rng.uniform(1.03, 1.12)
            down_factor = rng.uniform(0.88, 0.97)
            prog = [
                {"op": "scale_shape", "feature": up_f, "factor": up_factor},
                {"op": "scale_shape", "feature": down_f, "factor": down_factor}
            ]
            if len(prog) < 3 and rng.random() < 0.4:
                unit = rng.integers(0, state.h)
                prog.append({"op": "scale_unit_output", "feature": down_f, "unit": unit,
                             "factor": rng.uniform(0.9, 1.0)})
            out.append((parent, prog))
    elif target_list:
        for _ in range(6):
            parent = parent_pool[rng.integers(0, len(parent_pool))]
            f = target_list[0]
            prog = make_program(f, rng.choice(['reorder', 'reorder', 'subtle', 'unit_mix', 'aggressive']))
            if len(prog) < 3 and rng.random() < 0.2:
                unit = rng.integers(0, state.h)
                prog.append({"op": "scale_unit_output", "feature": f, "unit": unit,
                             "factor": rng.uniform(0.95, 1.05)})
            out.append((parent, prog))

    # Exploit successful parents with small refinements and targeted feature switches
    worked_parents = [h['archive_index'] for h in state.history if h.get('archive_index') is not None and h['passed']]
    if worked_parents:
        for _ in range(7):
            parent = worked_parents[rng.integers(0, len(worked_parents))]
            feat = rng.choice(list(target_features)) if target_features else rng.integers(0, state.d)
            prog = make_program(feat, 'subtle')
            if len(target_features) > 1 and rng.random() < 0.3:
                other = rng.choice([x for x in target_features if x != feat])
                prog.extend(make_program(other, 'subtle'))
            out.append((parent, prog[:3]))

    # Random exploration: mixed unit-level and small shape changes
    for _ in range(5):
        parent = parent_pool[rng.integers(0, len(parent_pool))]
        n_feats = min(rng.integers(1, 3), state.d)
        feats = rng.choice(range(state.d), size=n_feats, replace=False)
        prog = []
        for f in feats:
            r = rng.random()
            if r < 0.4:
                unit = rng.integers(0, state.h)
                prog.append({"op": "scale_unit_output", "feature": f, "unit": unit,
                             "factor": rng.uniform(0.95, 1.05)})
            elif r < 0.7:
                prog.append({"op": "scale_shape", "feature": f, "factor": rng.uniform(0.95, 1.05)})
            else:
                unit = rng.integers(0, state.h)
                prog.append({"op": "shift_unit", "feature": f, "unit": unit,
                             "delta": rng.uniform(-0.2, 0.2)})
        if len(prog) < 3 and rng.random() < 0.15:
            prog.append({"op": "shift_bias", "delta": rng.uniform(-0.05, 0.05)})
        out.append((parent, prog[:3]))

    return out
