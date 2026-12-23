"use client";

import { useEffect, useState } from "react";

const FACTS = [
  { emoji: "💧", title: "Hydration affects skin elasticity", text: "Moisturising right after a bath locks water into the skin." },
  { emoji: "☀️", title: "Sunscreen is the best anti-ageing step", text: "Daily broad-spectrum SPF prevents most visible photo-ageing." },
  { emoji: "🧴", title: "Eczema loves moisturiser", text: "Generous, frequent emollients reduce flares and steroid use." },
  { emoji: "🧬", title: "Psoriasis isn't contagious", text: "It's driven by an over-active immune system, not infection." },
  { emoji: "🌶️", title: "Rosacea has triggers", text: "Heat, spicy food and alcohol commonly cause flushing." },
  { emoji: "⚗️", title: "Not every active mixes", text: "Retinoids and AHAs together can irritate — alternate nights." },
];

export function FactCarousel() {
  const [i, setI] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setI((x) => (x + 1) % FACTS.length), 4500);
    return () => clearInterval(t);
  }, []);
  const f = FACTS[i];
  return (
    <div>
      <div key={i} className="glass animate-fade-up flex items-center gap-5 rounded-3xl px-7 py-6 text-left shadow-lg shadow-blush-200/40">
        <span className="animate-float text-4xl" aria-hidden>
          {f.emoji}
        </span>
        <div>
          <p className="font-medium text-blush-600">{f.title}</p>
          <p className="mt-1 text-sm text-muted">{f.text}</p>
        </div>
      </div>
      <div className="mt-5 flex justify-center gap-2">
        {FACTS.map((_, j) => (
          <button
            key={j}
            aria-label={`Fact ${j + 1}`}
            onClick={() => setI(j)}
            className={`h-2 rounded-full transition-all ${j === i ? "w-6 bg-blush-400" : "w-2 bg-blush-200"}`}
          />
        ))}
      </div>
    </div>
  );
}
