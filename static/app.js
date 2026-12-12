// Application Smart Parking : plan en temps réel, réservation, statistiques, prévision.

const COULEURS = ["#4caf50", "#f44336", "#ff9800", "#1e88e5"];   // libre, occupée, mal garée, réservée
const SVGNS = "http://www.w3.org/2000/svg";
let places = [];
let etats = [];
let heureCourante = new Date().getHours();

function afficherMessage(texte, ok) {
  const m = document.getElementById("message");
  m.textContent = texte;
  m.className = "message " + (ok ? "ok" : "erreur");
}

// ---------------------------------------------------------------- plan (SVG, en mètres)
async function chargerPlan() {
  const rep = await fetch("/api/places");
  places = (await rep.json()).places;
  const svg = document.getElementById("plan");
  const xs = places.flat().map(p => p[0]);
  const ys = places.flat().map(p => p[1]);
  const m = 1.0;                                       // marge en mètres
  const x0 = Math.min(...xs) - m, y0 = Math.min(...ys) - m;
  const w = Math.max(...xs) - x0 + m, h = Math.max(...ys) - y0 + m;
  svg.setAttribute("viewBox", `${x0} ${y0} ${w} ${h}`);

  places.forEach((q, k) => {
    const poly = document.createElementNS(SVGNS, "polygon");
    poly.setAttribute("points", q.map(p => p.join(",")).join(" "));
    poly.setAttribute("class", "place");
    poly.setAttribute("id", "place-" + (k + 1));
    poly.addEventListener("click", () => cliquerPlace(k + 1));
    svg.appendChild(poly);

    const cx = q.reduce((s, p) => s + p[0], 0) / q.length;
    const cy = q.reduce((s, p) => s + p[1], 0) / q.length;
    const t = document.createElementNS(SVGNS, "text");
    t.setAttribute("x", cx); t.setAttribute("y", cy);
    t.setAttribute("text-anchor", "middle"); t.setAttribute("dominant-baseline", "central");
    t.setAttribute("font-size", "1"); t.textContent = k + 1;
    svg.appendChild(t);
  });
}

// ---------------------------------------------------------------- état en temps réel
async function rafraichir() {
  try {
    const d = await (await fetch("/api/etat")).json();
    etats = d.etats;
    etats.forEach((s, k) => {
      const poly = document.getElementById("place-" + (k + 1));
      if (poly) {
        poly.setAttribute("fill", COULEURS[s]);
        const res = d.reservations[String(k + 1)];
        poly.innerHTML = `<title>Place ${k + 1} : ${d.noms[k]}${res ? " jusqu'à " + res : ""}</title>`;
      }
    });
    document.getElementById("n-libres").textContent = d.libres;
    document.getElementById("n-occupees").textContent = d.occupees;
    document.getElementById("n-malgarees").textContent = d.mal_garees;
    document.getElementById("n-reservees").textContent = d.reservees;
    document.getElementById("taux").textContent = d.taux + " %";
    document.getElementById("p15").textContent = d.prevision["15"] + " %";
    document.getElementById("p30").textContent = d.prevision["30"] + " %";
    document.getElementById("p60").textContent = d.prevision["60"] + " %";
    document.getElementById("heure").textContent = d.heure;
    heureCourante = parseInt(d.heure.slice(0, 2), 10);
    document.getElementById("tvideo").textContent = d.t_video;
    const m = document.getElementById("message");
    if (m.dataset.erreurServeur === "1") {            // le serveur répond de nouveau
      m.textContent = ""; m.dataset.erreurServeur = "0";
    }
  } catch (e) {
    document.getElementById("message").dataset.erreurServeur = "1";
    afficherMessage("Serveur injoignable : l'application est-elle lancée ?", false);
  }
  document.getElementById("camera").src = "/api/camera.jpg?t=" + Date.now();
}

// ---------------------------------------------------------------- réservation
async function cliquerPlace(numero) {
  const s = etats[numero - 1];
  if (s === 3) {
    if (!confirm(`Annuler la réservation de la place ${numero} ?`)) return;
    const r = await fetch("/api/annuler", { method: "POST", headers: { "Content-Type": "application/json" },
                                            body: JSON.stringify({ place: numero }) });
    const d = await r.json();
    afficherMessage(d.message, d.ok);
  } else if (s === 0) {
    const nom = prompt(`Réserver la place ${numero}. Votre nom :`, "");
    if (nom === null) return;
    const r = await fetch("/api/reserver", { method: "POST", headers: { "Content-Type": "application/json" },
                                             body: JSON.stringify({ place: numero, nom: nom }) });
    const d = await r.json();
    afficherMessage(d.message, d.ok);
  } else {
    afficherMessage(`La place ${numero} n'est pas libre (${s === 2 ? "véhicule mal garé" : "occupée"}).`, false);
  }
  rafraichir();
}

// ---------------------------------------------------------------- statistiques (canvas)
async function dessinerStats() {
  const d = await (await fetch("/api/stats")).json();
  document.getElementById("site-stats").textContent = `(historique PKLot, site ${d.site})`;
  const heures = Object.keys(d.par_heure).map(Number).sort((a, b) => a - b);
  const c = document.getElementById("stats");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, g = 40, b = 30;
  ctx.clearRect(0, 0, W, H);
  ctx.font = "12px Segoe UI, Arial";
  ctx.fillStyle = "#6b7280"; ctx.strokeStyle = "#e5e7eb";
  for (let v = 0; v <= 100; v += 25) {                 // grille horizontale
    const y = H - b - (H - b - 10) * v / 100;
    ctx.beginPath(); ctx.moveTo(g, y); ctx.lineTo(W - 10, y); ctx.stroke();
    ctx.fillText(v + " %", 4, y + 4);
  }
  const bw = (W - g - 10) / heures.length;
  const maintenant = heureCourante;
  heures.forEach((hr, i) => {
    const v = d.par_heure[hr];
    const hBar = (H - b - 10) * v / 100;
    ctx.fillStyle = hr === maintenant ? "#1e88e5" : "#90a4ae";
    ctx.fillRect(g + i * bw + 4, H - b - hBar, bw - 8, hBar);
    ctx.fillStyle = "#6b7280";
    ctx.fillText(hr + "h", g + i * bw + bw / 2 - 9, H - 10);
  });
}

chargerPlan().then(async () => {
  await rafraichir();
  dessinerStats();
  setInterval(rafraichir, 1000);
  setInterval(dessinerStats, 60000);
});
