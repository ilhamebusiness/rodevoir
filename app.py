import itertools

import matplotlib.pyplot as plt
import numpy as np
import pulp
import streamlit as st

st.set_page_config(page_title="Programmation linéaire", layout="wide")
st.title("Programmation linéaire : approche graphique et PuLP")
st.caption("Problème à 2 variables (x1, x2 ≥ 0)")

# ---------------------------------------------------------------
# 1. Saisie des données
# ---------------------------------------------------------------
st.sidebar.header("Données du problème")
sens = st.sidebar.radio("Objectif", ["Maximiser", "Minimiser"])

st.sidebar.subheader("Fonction objectif : Z = c1·x1 + c2·x2")
c1 = st.sidebar.number_input("c1", value=3.0)
c2 = st.sidebar.number_input("c2", value=2.0)

n = int(st.sidebar.number_input("Nombre de contraintes", 1, 10, 3, step=1))
defaults = [(2.0, 1.0, "<=", 18.0), (2.0, 3.0, "<=", 42.0), (3.0, 1.0, "<=", 24.0)]

st.sidebar.subheader("Contraintes : a·x1 + b·x2  (signe)  d")
constraints = []
for i in range(n):
    d = defaults[i] if i < len(defaults) else (1.0, 1.0, "<=", 10.0)
    st.sidebar.markdown(f"**Contrainte {i + 1}**")
    cols = st.sidebar.columns(4)
    a = cols[0].number_input("a", value=d[0], key=f"a{i}")
    b = cols[1].number_input("b", value=d[1], key=f"b{i}")
    s = cols[2].selectbox("signe", ["<=", ">=", "="], index=["<=", ">=", "="].index(d[2]), key=f"s{i}")
    r = cols[3].number_input("d", value=d[3], key=f"r{i}")
    constraints.append((a, b, s, r))

# Affichage du modèle
st.subheader("Modèle")
txt = f"**{sens} Z = {c1} x1 + {c2} x2**\n\nSous contraintes :\n\n"
for a, b, s, r in constraints:
    txt += f"- {a} x1 + {b} x2 {s} {r}\n"
txt += "- x1, x2 ≥ 0"
st.markdown(txt)


# ---------------------------------------------------------------
# 2. Fonctions géométriques (approche graphique)
# ---------------------------------------------------------------
def est_realisable(p, cons, tol=1e-7):
    x1, x2 = p
    if x1 < -tol or x2 < -tol:
        return False
    for a, b, s, r in cons:
        v = a * x1 + b * x2
        if s == "<=" and v > r + tol:
            return False
        if s == ">=" and v < r - tol:
            return False
        if s == "=" and abs(v - r) > tol:
            return False
    return True


def sommets(cons):
    """Intersections de toutes les droites (contraintes + axes) qui sont réalisables."""
    droites = [(a, b, r) for a, b, s, r in cons] + [(1, 0, 0), (0, 1, 0)]
    pts = []
    for (a1, b1, r1), (a2, b2, r2) in itertools.combinations(droites, 2):
        M = np.array([[a1, b1], [a2, b2]], dtype=float)
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        p = np.linalg.solve(M, np.array([r1, r2], dtype=float))
        if est_realisable(p, cons):
            if not any(np.allclose(p, q, atol=1e-6) for q in pts):
                pts.append(p)
    return pts


def ordonner(pts):
    c = np.mean(pts, axis=0)
    return sorted(pts, key=lambda p: np.arctan2(p[1] - c[1], p[0] - c[0]))


# ---------------------------------------------------------------
# 3. Résolution avec PuLP
# ---------------------------------------------------------------
def resoudre_pulp():
    prob = pulp.LpProblem("PL", pulp.LpMaximize if sens == "Maximiser" else pulp.LpMinimize)
    x1 = pulp.LpVariable("x1", lowBound=0)
    x2 = pulp.LpVariable("x2", lowBound=0)
    prob += c1 * x1 + c2 * x2, "Z"
    for i, (a, b, s, r) in enumerate(constraints):
        expr = a * x1 + b * x2
        if s == "<=":
            prob += expr <= r, f"C{i + 1}"
        elif s == ">=":
            prob += expr >= r, f"C{i + 1}"
        else:
            prob += expr == r, f"C{i + 1}"
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return pulp.LpStatus[prob.status], x1.value(), x2.value(), pulp.value(prob.objective)


# ---------------------------------------------------------------
# 4. Exécution
# ---------------------------------------------------------------
if st.button("Résoudre", type="primary"):
    statut, v1, v2, z = resoudre_pulp()

    tab1, tab2 = st.tabs(["Approche graphique", "Résolution PuLP"])

    # ---------- Onglet PuLP ----------
    with tab2:
        st.subheader("Résultat avec PuLP")
        st.write(f"**Statut :** {statut}")
        if statut == "Optimal":
            c = st.columns(3)
            c[0].metric("x1*", round(v1, 4))
            c[1].metric("x2*", round(v2, 4))
            c[2].metric("Z*", round(z, 4))
        elif statut == "Infeasible":
            st.error("Le problème n'a aucune solution réalisable.")
        elif statut == "Unbounded":
            st.warning("Le problème est non borné.")

    # ---------- Onglet graphique ----------
    with tab1:
        st.subheader("Approche graphique")
        pts_reels = sommets(constraints)

        if not pts_reels and statut != "Unbounded":
            st.error("Domaine réalisable vide.")
        else:
            # Limite d'affichage
            if pts_reels:
                m = max(10.0, 1.5 * max(max(p) for p in pts_reels))
            else:
                m = 10.0
            if statut == "Unbounded":
                m = max(m, 20.0)

            # Domaine borné par une boîte pour le dessin
            cons_box = constraints + [(1, 0, "<=", m), (0, 1, "<=", m)]
            pts_dessin = sommets(cons_box)

            fig, ax = plt.subplots(figsize=(8, 6))
            xs = np.linspace(0, m, 400)

            # Droites des contraintes
            for i, (a, b, s, r) in enumerate(constraints):
                label = f"{a}x1 + {b}x2 {s} {r}"
                if abs(b) > 1e-9:
                    ax.plot(xs, (r - a * xs) / b, label=label)
                else:
                    ax.axvline(r / a, label=label, color=f"C{i}")

            # Zone réalisable
            if len(pts_dessin) >= 3:
                poly = np.array(ordonner(pts_dessin))
                ax.fill(poly[:, 0], poly[:, 1], alpha=0.3, color="green", label="Domaine réalisable")

            # Sommets
            for p in pts_reels:
                ax.plot(p[0], p[1], "ko")
                ax.annotate(f"({p[0]:.2f}; {p[1]:.2f})", p, textcoords="offset points", xytext=(5, 5), fontsize=8)

            # Droite objectif passant par l'optimum
            if statut == "Optimal":
                if abs(c2) > 1e-9:
                    ax.plot(xs, (z - c1 * xs) / c2, "r--", linewidth=2, label=f"Z = {z:.2f}")
                elif abs(c1) > 1e-9:
                    ax.axvline(z / c1, color="r", linestyle="--", linewidth=2, label=f"Z = {z:.2f}")
                ax.plot(v1, v2, "r*", markersize=18, label="Solution optimale")

            ax.set_xlim(0, m)
            ax.set_ylim(0, m)
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
            st.pyplot(fig)

            # Tableau des sommets
            if pts_reels:
                st.markdown("**Sommets du domaine et valeur de Z**")
                tableau = [
                    {"x1": round(p[0], 4), "x2": round(p[1], 4), "Z": round(c1 * p[0] + c2 * p[1], 4)}
                    for p in pts_reels
                ]
                st.table(tableau)

            if statut == "Optimal":
                st.success(f"Solution optimale : x1 = {v1:.4f}, x2 = {v2:.4f}, Z = {z:.4f}")
            elif statut == "Unbounded":
                st.warning("Domaine non borné : la fonction objectif peut croître/décroître indéfiniment.")
else:
    st.info("Entre les données dans la barre latérale puis clique sur **Résoudre**.")