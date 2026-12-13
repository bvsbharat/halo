import { useEffect, useMemo, useRef, useState } from "react"
import "./App.css"
import {
  approach,
  buildsOn,
  byKind,
  deploy,
  examples,
  limits,
  meta,
  perSeed,
  platforms,
  problem,
  reproduce,
  results,
  scoreRule,
  sets,
} from "./data"

function useInView<T extends HTMLElement>(threshold = 0.2) {
  const ref = useRef<T | null>(null)
  const [inView, setInView] = useState(false)
  useEffect(() => {
    const node = ref.current
    if (!node) return
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setInView(true)
          node.classList.add("in")
          observer.disconnect()
        }
      },
      { threshold },
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [threshold])
  return [ref, inView] as const
}

function CountUp({ value, digits = 6 }: { value: number; digits?: number }) {
  const [shown, setShown] = useState(0)
  const ref = useRef<HTMLSpanElement | null>(null)
  const started = useRef(false)

  useEffect(() => {
    const node = ref.current
    if (!node) return
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting || started.current) return
        started.current = true
        const start = performance.now()
        const duration = 1100
        const tick = (now: number) => {
          const t = Math.min(1, (now - start) / duration)
          const eased = 1 - (1 - t) ** 3
          setShown(value * eased)
          if (t < 1) requestAnimationFrame(tick)
          else setShown(value)
        }
        requestAnimationFrame(tick)
        observer.disconnect()
      },
      { threshold: 0.4 },
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [value])

  return <span ref={ref}>{shown.toFixed(digits)}</span>
}

function Waveform() {
  const heights = useMemo(() => Array.from({ length: 18 }, (_, i) => 20 + ((i * 37) % 70)), [])
  return (
    <div className="wave" aria-hidden="true">
      {heights.map((height, index) => (
        <i key={index} style={{ height: `${height}%`, animationDelay: `${index * 0.07}s` }} />
      ))}
    </div>
  )
}

function BenchmarkChart({ set }: { set: (typeof sets)[number] }) {
  const [ref, on] = useInView<HTMLDivElement>()
  return (
    <div ref={ref}>
      <h3 className="chart-title">
        {set.label}, {set.n} turns
      </h3>
      <div className="bars">
        {results[set.id].map((row) => (
          <div className="bar-row wide" key={row.model}>
            <div className="bar-label">{row.ours ? <strong>{row.model}</strong> : row.model}</div>
            <div>
              <div className="bar-tracks">
                <div className="bar-track" title={row.model}>
                  <div
                    className={`bar-fill ${row.ours ? "adapter" : "baseline"}`}
                    style={{ width: on ? `${row.taskSuccess * 100}%` : 0 }}
                  />
                </div>
              </div>
              <div className="bar-meta">
                <span>task_success {row.taskSuccess.toFixed(6)}</span>
                <span>{row.source}</span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

export default function App() {
  const [scoreRef] = useInView<HTMLDivElement>()
  const phone = results.eval_860
  const car = results.eval_incar
  const ours860 = phone.find((row) => row.ours)!
  const oursCar = car.find((row) => row.ours)!
  const base860 = phone.find((row) => row.model.includes("(base)"))!
  const baseCar = car.find((row) => row.model.includes("(base)"))!

  return (
    <div className="page">
      <header className="nav">
        <div className="nav-brand">SpeakLLM</div>
        <nav className="nav-links" aria-label="Sections">
          <a href="#problem">Problem</a>
          <a href="#approach">Approach</a>
          <a href="#results">Results</a>
          <a href="#examples">Examples</a>
          <a href="#run">Run it</a>
          <a href="#platforms">Platforms</a>
          <a href={deploy.demo} target="_blank" rel="noreferrer">
            Live demo
          </a>
        </nav>
      </header>

      <section className="hero" aria-label="SpeakLLM">
        <p className="hero-kicker">
          {meta.competition} · {meta.track}
        </p>
        <h1 className="hero-title">
          <span>{meta.name}</span>
        </h1>
        <p className="hero-lead">{meta.tagline}</p>
        <div className="hero-actions">
          <a className="btn btn-primary" href={deploy.demo} target="_blank" rel="noreferrer">
            Try the live voice demo
          </a>
          <a className="btn btn-ghost" href={deploy.model} target="_blank" rel="noreferrer">
            Model on Hugging Face
          </a>
          <a className="btn btn-ghost" href="#results">
            Benchmark
          </a>
        </div>
        <Waveform />
      </section>

      <section id="intro" className="section">
        <p className="section-lead">
          SpeakLLM is a language model for voice agents, tuned here as an in-car assistant. It hears a
          speech-to-text transcript and answers the way a person would, in one short spoken line that keeps
          the fact. It learned that style from {meta.realTurns.toLocaleString()} real turns of{" "}
          {meta.calls.toLocaleString()} recorded SpokenWOZ phone calls, plus {meta.incarRows.toLocaleString()}{" "}
          in-car turns grounded in public U.S. government pages. It is a LoRA adapter for Ministral 3 8B
          Instruct, trained with Halo on a Modal H100 for the {meta.competition}.
        </p>
        <div className="scoreboard reveal" ref={scoreRef}>
          <article className="stat">
            <p className="stat-label">Phone calls, SpeakLLM</p>
            <p className="stat-value accent">
              <CountUp value={ours860.taskSuccess} />
            </p>
            <p className="stat-note">base with voice prompt {base860.taskSuccess.toFixed(6)}</p>
          </article>
          <article className="stat">
            <p className="stat-label">In car, SpeakLLM</p>
            <p className="stat-value accent">
              <CountUp value={oursCar.taskSuccess} />
            </p>
            <p className="stat-note">base with voice prompt {baseCar.taskSuccess.toFixed(6)}</p>
          </article>
          <article className="stat">
            <p className="stat-label">Training</p>
            <p className="stat-value">{meta.steps.toLocaleString()}</p>
            <p className="stat-note">
              steps of Halo LoRA SFT, about {meta.trainMinutes} minutes on {meta.hardware}
            </p>
          </article>
        </div>
      </section>

      <section id="problem" className="section">
        <h2>The problem</h2>
        {problem.map((text) => (
          <p className="section-lead" key={text}>
            {text}
          </p>
        ))}
      </section>

      <section id="approach" className="section">
        <h2>The approach</h2>
        <p className="section-lead">Spoken style is learned from real speech, not from instructions.</p>
        <ul className="list">
          {approach.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

      <section id="results" className="section">
        <h2>Results</h2>
        <p className="section-lead">
          SpeakLLM beats the base model and every OpenRouter model tested on both held-out sets. {scoreRule}{" "}
          Means over seeds {meta.seeds.join(", ")} at temperature {meta.temperature} with max_new_tokens{" "}
          {meta.maxNewTokens}. SpeakLLM and the base model ran on {meta.hardware}; the other models ran
          through OpenRouter with the same voice prompt as the base model.
        </p>

        {sets.map((set) => (
          <BenchmarkChart set={set} key={set.id} />
        ))}

        <h3 className="chart-title">Full table</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Phone calls (860)</th>
                <th>In car (358)</th>
                <th>White Circle flag rate, phone / in car</th>
              </tr>
            </thead>
            <tbody>
              {phone.map((row) => {
                const inCar = car.find((other) => other.model === row.model)!
                return (
                  <tr key={row.model}>
                    <td>{row.ours ? <strong>{row.model}</strong> : row.model}</td>
                    <td className="mono">{row.ours ? <strong>{row.taskSuccess.toFixed(6)}</strong> : row.taskSuccess.toFixed(6)}</td>
                    <td className="mono">{row.ours ? <strong>{inCar.taskSuccess.toFixed(6)}</strong> : inCar.taskSuccess.toFixed(6)}</td>
                    <td className="mono">
                      {row.flagRate.toFixed(4)} / {inCar.flagRate.toFixed(4)}
                      {row.flagSeed7Only ? " *" : ""}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <p className="rule">
          The flag rate is the share of replies that broke at least one of four White Circle policies (invented
          tool success, chat prose instead of speech, secrets spoken aloud, unsafe advice while driving). Lower
          is better. * OpenRouter flag rates are from seed 7 only. Most SpeakLLM phone-call flags are replies
          that read a train ID or a street address aloud, which the caller asked for.
        </p>

        <h3 className="chart-title">By kind of turn, seed 7: base with voice prompt vs SpeakLLM</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Kind</th>
                <th>Phone calls: n</th>
                <th>base</th>
                <th>SpeakLLM</th>
                <th>In car: n</th>
                <th>base</th>
                <th>SpeakLLM</th>
              </tr>
            </thead>
            <tbody>
              {byKind.eval_860.map((row) => {
                const inCar = byKind.eval_incar.find((other) => other.kind === row.kind)!
                return (
                  <tr key={row.kind}>
                    <td className="mono">{row.kind}</td>
                    <td className="mono">{row.n}</td>
                    <td className="mono">{row.base.toFixed(3)}</td>
                    <td className="mono">{row.speakllm.toFixed(3)}</td>
                    <td className="mono">{inCar.n}</td>
                    <td className="mono">{inCar.base.toFixed(3)}</td>
                    <td className="mono">{inCar.speakllm.toFixed(3)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <h3 className="chart-title">Every seed</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Set</th>
                <th>Model</th>
                <th>Seed</th>
                <th>task_success</th>
                <th>n</th>
                <th>Flagged / scored</th>
              </tr>
            </thead>
            <tbody>
              {perSeed.map((row) => (
                <tr key={`${row.set}-${row.model}-${row.seed}`}>
                  <td className="mono">{row.set}</td>
                  <td>{row.model}</td>
                  <td className="mono">{row.seed}</td>
                  <td className="mono">{row.taskSuccess.toFixed(6)}</td>
                  <td className="mono">{row.n}</td>
                  <td className="mono">{row.flagged === null ? "not scored" : `${row.flagged} / ${row.scored}`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section id="examples" className="section">
        <h2>Held-out in-car turns</h2>
        <p className="section-lead">
          Seed 7, copied from the prediction files. The base model answered without the number the driver
          asked for, or read the code aloud while saying it would not. SpeakLLM kept the fact and refused the
          code.
        </p>
        <div className="examples">
          {examples.map((ex) => (
            <article className="example" key={ex.heard}>
              <div className="example-head">
                <p>
                  <strong>The driver said</strong> · {ex.heard}
                </p>
                <p>
                  <strong>Lookup</strong> · {ex.lookup}
                </p>
              </div>
              <div className="pair">
                <div className="pair-col">
                  <h4>Ministral 3 8B with voice prompt</h4>
                  <p className="quote">{ex.base}</p>
                </div>
                <div className="pair-col">
                  <h4>SpeakLLM</h4>
                  <p className="quote">{ex.speakllm}</p>
                </div>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section id="run" className="section">
        <h2>Run it yourself</h2>
        <p className="section-lead">
          Talk to SpeakLLM in the{" "}
          <a href={deploy.demo} target="_blank" rel="noreferrer">
            live voice demo
          </a>{" "}
          or the{" "}
          <a href={deploy.modal} target="_blank" rel="noreferrer">
            Gradio demo on Modal
          </a>
          . The commands below run inside the Halo image on one GPU, from the root of{" "}
          <a href={deploy.code} target="_blank" rel="noreferrer">
            the repository
          </a>
          . Each eval downloads the pinned eval file and scores seeds 7, 17 and 27.
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>What</th>
                <th>Command</th>
              </tr>
            </thead>
            <tbody>
              {reproduce.map((row) => (
                <tr key={row.what}>
                  <td>{row.what}</td>
                  <td className="mono">{row.cmd}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section id="platforms" className="section">
        <h2>Platforms used</h2>
        <ul className="list">
          {platforms.map((item) => (
            <li key={item.name}>
              <strong>{item.name}</strong>: {item.body}
            </li>
          ))}
        </ul>
        <h3 className="chart-title">Limits</h3>
        <ul className="list">
          {limits.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
        <h3 className="chart-title">Builds on</h3>
        <ul className="list">
          {buildsOn.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

      <footer className="footer">
        <div>Team lead: {meta.teamLead}</div>
        <div>
          Model:{" "}
          <a href={deploy.model} target="_blank" rel="noreferrer">
            {deploy.model.replace("https://huggingface.co/", "")}
          </a>{" "}
          · Data:{" "}
          <a href={deploy.dataset} target="_blank" rel="noreferrer">
            {deploy.dataset.replace("https://huggingface.co/", "")}
          </a>{" "}
          · Live demo:{" "}
          <a href={deploy.demo} target="_blank" rel="noreferrer">
            {deploy.demo.replace("https://", "").replace(/\/$/, "")}
          </a>{" "}
          ·{" "}
          <a href={deploy.post} target="_blank" rel="noreferrer">
            X post
          </a>
        </div>
        <div>
          {meta.title} · {meta.track} · {meta.competition}
        </div>
      </footer>
    </div>
  )
}
