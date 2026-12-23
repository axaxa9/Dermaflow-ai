import Link from "next/link";
import { ArrowRight, Camera, Globe, ShieldCheck } from "lucide-react";
import { FactCarousel } from "@/components/FactCarousel";

const features = [
  { icon: ShieldCheck, title: "Trusted knowledge", text: "Answers grounded in dermatology leaflets, with page-level citations." },
  { icon: Camera, title: "Photo analysis", text: "Upload a skin photo for an objective description and possible matches." },
  { icon: Globe, title: "Up to date", text: "Falls back to trusted medical sites when our library doesn't know." },
];

export default function Home() {
  return (
    <main className="bg-aura relative min-h-screen overflow-hidden">
      <div className="pointer-events-none absolute -top-24 left-1/2 h-[36rem] w-[36rem] -translate-x-1/2 rounded-full bg-blush-500/20 blur-3xl" />

      <section className="relative mx-auto flex max-w-5xl flex-col items-center px-6 pt-28 text-center">
        <p className="font-display text-3xl text-ink/80 sm:text-4xl">Do you know?</p>
        <h1 className="font-display text-gradient mt-6 text-6xl font-semibold tracking-tight sm:text-8xl">
          DermaFlow AI<span className="text-blush-300">.</span>
        </h1>
        <p className="mt-6 text-lg text-muted sm:text-xl">Your skin speaks. We help you understand.</p>

        <Link
          href="/chat"
          className="group mt-10 inline-flex items-center gap-2 rounded-full bg-gradient-to-r from-blush-500 to-blush-400 px-7 py-3.5 font-medium text-white shadow-[0_0_24px_rgba(255,20,147,0.6)] transition hover:shadow-[0_0_36px_rgba(255,20,147,0.85)]"
        >
          Start a consultation
          <ArrowRight className="h-4 w-4 transition group-hover:translate-x-0.5" />
        </Link>

        <div className="mt-16 w-full max-w-xl">
          <FactCarousel />
        </div>
      </section>

      <section className="relative mx-auto mt-20 grid max-w-5xl gap-4 px-6 pb-24 sm:grid-cols-3">
        {features.map(({ icon: Icon, title, text }) => (
          <div key={title} className="glass rounded-2xl p-5 text-left shadow-sm">
            <Icon className="h-5 w-5 text-blush-500" />
            <h3 className="mt-3 font-medium">{title}</h3>
            <p className="mt-1 text-sm text-muted">{text}</p>
          </div>
        ))}
      </section>

      <footer className="relative pb-8 text-center text-xs text-muted">
        DermaFlow provides health information, not medical advice. Always consult a dermatologist for diagnosis.
      </footer>
    </main>
  );
}
