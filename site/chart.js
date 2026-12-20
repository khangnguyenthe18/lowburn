// Starts the hero bar's one animation when it comes into view.
(() => {
  const row = document.querySelector(".hero .shrink");
  if (!row || !("IntersectionObserver" in window)) return;
  document.documentElement.classList.add("js");
  const seen = new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting)) {
      row.classList.add("play");
      seen.disconnect();
    }
  }, { threshold: 0.6 });
  seen.observe(row);
})();

// Hover and focus tooltips for the cost bars. Each segment carries its own text in data-tip.
(() => {
  const segments = document.querySelectorAll("[data-tip]");
  if (!segments.length) return;

  const tip = document.createElement("div");
  tip.className = "tip";
  tip.id = "chart-tip";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  document.body.append(tip);
  let current = null;

  const show = (el) => {
    current?.removeAttribute("aria-describedby");
    current = el;
    el.setAttribute("aria-describedby", tip.id);
    tip.textContent = el.dataset.tip;
    tip.hidden = false;
    const box = el.getBoundingClientRect();
    const size = tip.getBoundingClientRect();
    const pageWidth = document.documentElement.clientWidth;
    const left = Math.min(Math.max(8, box.left + box.width / 2 - size.width / 2), pageWidth - size.width - 8);
    // Above the bar, or below it when there is no room above.
    const top = box.top - size.height - 8 >= 8 ? box.top - size.height - 8 : box.bottom + 8;
    tip.style.left = `${left + window.scrollX}px`;
    tip.style.top = `${top + window.scrollY}px`;
  };
  const hide = () => {
    tip.hidden = true;
    current?.removeAttribute("aria-describedby");
    current = null;
  };

  for (const el of segments) {
    el.addEventListener("pointerenter", () => show(el));
    el.addEventListener("pointerleave", (event) => { if (event.pointerType === "mouse") hide(); });
    el.addEventListener("pointerdown", () => show(el));   // a tap shows it on touch screens
    el.addEventListener("focus", () => show(el));
    el.addEventListener("blur", hide);
  }
  // A tap anywhere else closes it.
  document.addEventListener("pointerdown", (event) => { if (!event.target.closest?.("[data-tip]")) hide(); });
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") hide(); });
  window.addEventListener("scroll", hide, { passive: true });
})();
