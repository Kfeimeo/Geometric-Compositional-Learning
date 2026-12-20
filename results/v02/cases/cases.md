# v0.2 case studies (development subset)

Selection rule: first match in file order among expressions with at most 16 strokes. Ground truth is used only for selection/annotation.

## Case A - Same geometry, different result

- sample: `form_058_E463`
- ground truth: `h_{xy}\neq0`
- reason: Exact subdivision leaves the centerline unchanged (Hausdorff distance at floating-point level) but v0.1's primitive-count, zone-direction and density features are sums over primitives with 9 sample points each, so the classifier posteriors move and the K-best segmentation / labels change.

![case A](case_A_form_058_E463.png)

**before**: `h _ { x y } \neq 0`; energy {}; top candidates [(-1.6, 'h _ { x y } \\neq 0'), (-3.93, 'h x y \\neq 0'), (-5.08, 'h _ { x y } - + 0')]

**after**: `\lim \neq 0`; energy {}; top candidates [(-5.28, '\\lim \\neq 0'), (-5.73, 'h _ { x y } \\neq 0'), (-6.53, '\\log y \\neq 0')]

## Case B - Different stroke segmentation, formula still correct (controlled)

- sample: `form_045_E357`
- ground truth: `x^4 - x^8`
- reason: No natural instance exists: among the correct dev predictions of K7_K4d, 0 use a stroke grouping that differs from the annotation. The controlled counterpart is shown: the writer's strokes are replaced by twice as many strokes with identical geometry; the system groups the pieces back into the same symbols because its symbol features are additive line integrals over the support.

![case B](case_B_form_045_E357.png)

**before**: `x ^ { 4 } - x ^ { 8 }`; energy {'seg': -0.476, 'cls': -0.0, 'rel': -0.004, 'rec': 0.0}; top candidates [(-0.48, 'x ^ { 4 } - x ^ { 8 }'), (-0.73, 'x ^ { c 1 } - x ^ { 8 }'), (-7.54, 'x ^ { 4 } - 3 C ^ { 8 }')]

**after**: `x ^ { 4 } - x ^ { 8 }`; energy {'seg': 3.354, 'cls': -0.0, 'rel': -0.004, 'rec': 0.0}; top candidates [(3.35, 'x ^ { 4 } - x ^ { 8 }'), (3.02, 'x ^ { c 1 } - x ^ { 8 }'), (1.42, 'x ^ { 4 } - - x ^ { 8 }')]

## Case C - Correct segmentation pruned by the top-3 beam

- sample: `form_046_E363`
- ground truth: `da = \sin^3 \theta d\theta`
- reason: The annotated grouping is representable and is ranked 8 by the local segmentation score, but only the 3 best segmentations are passed to the parser, so the correct interpretation is never scored globally.

![case C](case_C_form_046_E363.png)

**result**: `o ( 0 ( ^ { = \sin ^ { 3 } \theta _ { 0 } ( \theta }`; energy {'seg': -1.341, 'cls': -0.553, 'rel': -0.057, 'rec': 0.0}; top candidates [(-1.73, 'o ( 0 ( ^ { = \\sin ^ { 3 } \\theta _ { 0 } ( \\theta }'), (-2.1, '0 ( a = \\sin ^ { 3 } \\theta _ { 0 } ( \\theta'), (-2.71, '0 ( 0 ( ^ { = \\sin ^ { 3 } \\theta d \\theta }')]

## Case D - Correct candidate exists, ranking fails

- sample: `form_048_E380`
- ground truth: `\frac{9}{7}`
- reason: The correct interpretation was generated and parsed but loses by 0.61; the largest weighted gap is in the 'seg' term (seg = segmentation/pair score, cls = symbol log-posteriors, rel = layout).

![case D](case_D_form_048_E380.png)

**result**: `= ^ { 9 }`; energy {'seg': -0.59, 'cls': -0.0, 'rel': -0.018, 'rec': 0.0}; top candidates [(-0.63, '= ^ { 9 }'), (-1.03, 'g _ { 7 }'), (-1.03, 'g _ { 7 }')]

## Case E - High-level parse corrects the low-level segmentation

- sample: `form_069_E551`
- ground truth: `\frac{1}{3!1!}`
- reason: High-level feedback changed the low-level grouping (stroke 1: bar with 1 strokes above and 4 below); the constrained re-search produced a cover with better TOTAL energy that is correct.

![case E](case_E_form_069_E551.png)

**before**: `+ _ { 3 ! 1 ! }`; energy {'seg': -0.599, 'cls': -0.0, 'rel': -0.555, 'rec': 0.0}; top candidates [(-1.71, '+ _ { 3 ! 1 ! }'), (-2.42, '= ^ { 1 } _ { 3 } . 1 !'), (-3.78, '+ _ { . } _ { 3 ^ { 1 1 ! } }')]

**after**: `\frac { 1 } { 3 ! 1 ! }`; energy {'seg': -1.345, 'cls': -0.0, 'rel': -0.071, 'rec': 0.0}; top candidates [(-1.71, '+ _ { 3 ! 1 ! }'), (-1.88, '\\frac { 1 _ { . } } { 3 ^ { 1 1 ! } }'), (-2.42, '= ^ { 1 } _ { 3 } . 1 !')]

## Case F - High-level constraint introduces an error

- sample: `form_076_E603`
- ground truth: `\left[\sin(\pi j)\right]^{-1}`
- reason: High-level feedback changed the low-level grouping (forced-candidate move accepted ({'tried': 16, 'accepted': 1}); no unapply constraint was accepted); the constrained re-search produced a cover with better TOTAL energy that is wrong - the locally better-scoring grouping was not the intended one.

![case F](case_F_form_076_E603.png)

**before**: `[ \sin ( \pi j ) ] ^ { - 1 }`; energy {'seg': -1.607, 'cls': -0.0, 'rel': -0.489, 'rec': 0.0}; top candidates [(-2.58, '[ \\sin ( \\pi j ) ] ^ { - 1 }'), (-2.74, '[ s \\sin ( \\pi j ) ] ^ { - 1 }'), (-4.16, '[ s _ { 1 } u ( \\pi j ) ] ^ { - 1 }')]

**after**: `[ \sin ( \sin ^ { 1 } ) ] ^ { - 1 }`; energy {'seg': -2.345, 'cls': -0.067, 'rel': -0.008, 'rec': 0.0}; top candidates [(-2.39, '[ \\sin ( \\sin ^ { 1 } ) ] ^ { - 1 }'), (-2.45, '[ \\sin ( - _ { 1 } \\sin ) ] ^ { - 1 }'), (-2.45, '[ \\sin ( - _ { 1 } \\sin ) ] ^ { - 1 }')]

## Case G - Identical pixel reconstruction, different semantics

- sample: `form_045_E353`
- ground truth: `x\in C`
- reason: Both interpretations are complete covers of the same primitives; rendering the explained primitives gives the same image, so an unconstrained reconstruction error cannot prefer either (error 0 for both). Only a prior over what a symbol may look like (template energy) or the layout model separates them.

![case G](case_G_form_045_E353.png)
