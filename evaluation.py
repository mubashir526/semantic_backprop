import multiprocessing
import sympy as sp
import numpy as np
import time

def _sympy_check_equivalence(expr_pred_str, expr_true_str, return_dict):
    """
    Subprocess worker executing strict symbolic analysis ensuring
    we handle the Equation 6 specification accurately.
    """
    try:
        # Re-parse to avoid passing complex sympy objects across memory bounds in Windows
        expr_pred = sp.sympify(expr_pred_str)
        expr_true = sp.sympify(expr_true_str)
        
        # 1. f - f^ = c
        diff = sp.simplify(expr_pred - expr_true)
        if diff.is_constant():
            return_dict['result'] = True
            return
            
        # 2. f / f^ = c
        ratio = sp.simplify(expr_pred / expr_true)
        if ratio.is_constant() and ratio != 0:
            return_dict['result'] = True
            return
            
        return_dict['result'] = False
    except Exception:
        return_dict['result'] = False

def _sympy_simplify_complexity(expr_pred_str, return_dict):
    try:
        expr_pred = sp.sympify(expr_pred_str)
        simplified = sp.simplify(expr_pred)
        return_dict['count'] = sp.count_ops(simplified)
    except Exception:
        pass

def get_simplified_complexity(tree):
    """
    Tracks 'Simplified Complexity' as described by SRBench.
    """
    try:
        expr_pred = tree.evaluate_sympy()
        expr_pred_str = str(expr_pred)
        
        manager = multiprocessing.Manager()
        return_dict = manager.dict()
        return_dict['count'] = sp.count_ops(expr_pred) # raw baseline
        
        p = multiprocessing.Process(target=_sympy_simplify_complexity, args=(expr_pred_str, return_dict))
        p.start()
        p.join(timeout=2.0)
        
        if p.is_alive():
            p.terminate()
            p.join()
            
        return return_dict['count']
    except Exception:
        return 999 # Max penalty if completely unparsable

def check_symbolic_accuracy(tree, true_formula_str, context_num, y_true_num):
    """
    Uses Sympy to find analytical equivalence (Eq. 6).
    If it hangs > 2s or fails, forces dynamic numerical float grid tracking.
    """
    # 1. ANALYTICAL SYMPY
    try:
        expr_pred_str = str(tree.evaluate_sympy())
        
        manager = multiprocessing.Manager()
        return_dict = manager.dict()
        return_dict['result'] = False
        
        p = multiprocessing.Process(target=_sympy_check_equivalence, args=(expr_pred_str, true_formula_str, return_dict))
        p.start()
        p.join(timeout=2.0)
        
        if p.is_alive():
            p.terminate()
            p.join()
        elif return_dict.get('result', False):
            # Analytical Match verified!
            return True
            
    except Exception as e:
        pass # Sympy crashed (e.g. invalid symbols etc), drop down to numerical
        
    # 2. NUMERICAL GRID FALLBACK (Equation 6)
    try:
        y_pred = tree.evaluate_numeric(context_num)
        if np.isscalar(y_pred):
            y_pred = np.full(y_true_num.shape, y_pred)
            
        # Isolate extreme values from crashing stats
        valid_mask = np.isfinite(y_pred) & np.isfinite(y_true_num)
        
        if np.sum(valid_mask) > 0:
            y_p = y_pred[valid_mask]
            y_t = y_true_num[valid_mask]

            # Case: f - f^ = 0
            if np.allclose(y_p, y_t, atol=1e-9):
                return True
                
            # Case f - f^ = c
            diff = y_p - y_t
            if np.var(diff) < 1e-9:
                return True
                
            # Case f / f^ = c (c must be non-zero to be a valid scaling constant)
            ratio_mask = np.abs(y_t) > 1e-9
            if np.sum(ratio_mask) > 0:
                ratio = y_p[ratio_mask] / y_t[ratio_mask]
                # Avoid trivial zeros overriding variance checks
                if np.var(ratio) < 1e-9 and np.mean(np.abs(ratio)) > 1e-9:
                    return True
    except Exception:
        pass
        
    return False

def calculate_r2(y_true, y_pred):
    if np.isscalar(y_pred):
        y_pred = np.full(y_true.shape, y_pred)
        
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1 - (ss_res / ss_tot)
