import { useEffect, useMemo, useRef, useState } from "react"
import "./App.css"
import {
  buildsOn,
  byKind,
  deploy,
  examples,
  features,
  headline,
  limits,
  meta,
  method,
  modelOrder,
  reproduce,
  seeds,
  v2,
} from "./data"

const bySetThenModel = <T extends { set: string; model: string }>(rows: readonly T[]) =>
  [...rows].sort((a, b) =>
    a.set === b.set ? modelOrder(a.model) - modelOrder(b.model) : a.set === "eval_860" ? -1 : 1,
  )

function formatPct(value: number, digits = 1) {
  return `${(value * 100).toFixed(digits)}%`
}

function useReveal<T extends HTMLElement>() {
  const ref = useRef<T | null>(null)
  useEffect(() => {
    const node = ref.current
    if (!node) return
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          node.classList.add("in")
          observer.disconnect()
        }
      },
      { threshold: 0.18 },
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [])
  return ref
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
  const heights = useMemo(
    () => Array.from({ length: 18 }, (_, i) => 20 + ((i * 37) % 70)),
    [],
  )
  return (
    <div className="wave" aria-hidden="true">
      {heights.map((height, index) => (
        <i
          key={index}
          style={{
            height: `${height}%`,
            animationDelay: `${index * 0.07}s`,
          }}
        />
      ))}
    </div>
  )
}

export default function App() {
  const resultRef = useReveal<HTMLDivElement>()
  const kindRef = useReveal<HTMLDivElement>()
  const [barsOn, setBarsOn] = useState(false)

  useEffect(() => {
    const node = kindRef.current
    if (!node) return
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setBarsOn(true)
          observer.disconnect()
        }
      },
      { threshold: 0.2 },
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [kindRef])

  return (
    <div className="page">
      <header className="nav">
        <div className="nav-brand">SpeakLLM</div>
        <nav className="nav-links" aria-label="Sections">
          <a href="#features">Model</a>
          <a href="#result">Result</a>
          <a href="#breakdown">Breakdown</a>
          <a href="#method">Method</a>
          <a href="#examples">Examples</a>
          <a href="#limits">Limits</a>
          <a href="#deploy">Run it</a>
          <a href={deploy.demo} target="_blank" rel="noreferrer">Live demo</a>
        </nav>
      </header>

      <section className="hero" aria-label="SpeakLLM">
        <p className="hero-kicker">
          {meta.competition} · {meta.track}
        </p>
        <h1 className="hero-title">
          <span>SpeakLLM</span>
        </h1>
        <p className="hero-lead">{meta.tagline}</p>
        <div className="hero-actions">
          <a className="btn btn-primary" href={deploy.demo} target="_blank" rel="noreferrer">
            Try the live voice demo
          </a>
          <a className="btn btn-ghost" href={deploy.model} target="_blank" rel="noreferrer">
            Model on Hugging Face
          </a>
          <a className="btn btn-ghost" href="#result">
            See measured lift
          </a>
        </div>
        <Waveform />
      </section>

      <section id="features" className="section">
        <h2>What SpeakLLM-3-8B-Instruct does</h2>
        <p className="section-lead">
          Most models are trained to chat in writing. SpeakLLM is trained on
          real phone calls to talk like a person.{" "}
          <a href={deploy.demo} target="_blank" rel="noreferrer">
            Talk to it in the live demo
          </a>
          .
        </p>
        <ul className="list">
          {features.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

      <section id="result" className="section">
        <h2>Measured result</h2>
        <p className="section-lead">
          Held-out <span className="mono">{meta.metric}</span> on {meta.n} turns.
          Baseline is the same Ministral 3 8B checkpoint with a long voice
          prompt and no fine-tune. Adapter is SpeakLLM LoRA. Temperature{" "}
          {meta.temperature}, max_new_tokens {meta.maxNewTokens}, seeds{" "}
          {meta.seeds.join(" / ")}. Hardware: {meta.hardware}.
        </p>

        <div className="scoreboard reveal" ref={resultRef}>
          <article className="stat">
            <p className="stat-label">Baseline</p>
            <p className="stat-value">
              <CountUp value={headline.baseline} />
            </p>
            <p className="stat-note">Prompt-only chat model</p>
          </article>
          <article className="stat">
            <p className="stat-label">SpeakLLM adapter</p>
            <p className="stat-value accent">
              <CountUp value={headline.adapter} />
            </p>
            <p className="stat-note">After Halo LoRA SFT</p>
          </article>
          <article className="stat">
            <p className="stat-label">Absolute lift</p>
            <p className="stat-value accent">
              +<CountUp value={headline.lift} />
            </p>
            <p className="stat-note">
              {headline.relative.toFixed(2)}× relative · speak{" "}
              {formatPct(0.331)} → {formatPct(0.998)}
            </p>
          </article>
        </div>

        <div className="meta-row">
          <span className="chip">{meta.model}</span>
          <span className="chip">{meta.hardware}</span>
          <span className="chip">n={meta.n}</span>
          <span className="chip">train={meta.trainRows}</span>
          <span className="chip">pauses={meta.measuredPauses}</span>
        </div>
      </section>

      <section id="breakdown" className="section">
        <div ref={kindRef}>
        <h2>Full analysis</h2>
        <p className="section-lead">
          All three seeds matched under greedy decode. The lift is almost
          entirely on the 855 speak rows. The single held-out{" "}
          <span className="mono">tool_ok</span> case still needs work: baseline
          scored 1, adapter scored 0.
        </p>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Seed</th>
                <th>Baseline</th>
                <th>Adapter</th>
                <th>Δ</th>
              </tr>
            </thead>
            <tbody>
              {seeds.map((row) => (
                <tr key={row.seed}>
                  <td className="mono">{row.seed}</td>
                  <td className="mono">{row.baseline.toFixed(6)}</td>
                  <td className="mono">{row.adapter.toFixed(6)}</td>
                  <td className="mono">
                    +{(row.adapter - row.baseline).toFixed(6)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="bars">
          {byKind.map((row) => (
            <div className="bar-row" key={row.kind}>
              <div className="bar-label">
                {row.kind}
                <div>n={row.n}</div>
              </div>
              <div>
                <div className="bar-tracks">
                  <div className="bar-track" title="baseline">
                    <div
                      className="bar-fill baseline"
                      style={{ width: barsOn ? `${row.baseline * 100}%` : 0 }}
                    />
                  </div>
                  <div className="bar-track" title="adapter">
                    <div
                      className="bar-fill adapter"
                      style={{ width: barsOn ? `${row.adapter * 100}%` : 0 }}
                    />
                  </div>
                </div>
                <div className="bar-meta">
                  <span>
                    base {row.baseline.toFixed(3)} · adapt{" "}
                    {row.adapter.toFixed(3)}
                  </span>
                  <span>{row.note}</span>
                </div>
              </div>
            </div>
          ))}
        </div>
        </div>
      </section>

      <section id="v2" className="section">
        <h2>v2: in-car assistant (measured, not judged)</h2>
        <p className="section-lead">
          v2 adds {v2.incarRows.toLocaleString()} in-car rows (EV charging,
          navigation, climate, owner-manual questions) written by{" "}
          <span className="mono">{v2.teacher}</span> from public-domain U.S.
          government pages scraped with Firecrawl, mixed with{" "}
          {v2.spokenwozRows.toLocaleString()} SpokenWOZ rows. The fresh in-car
          eval set has {v2.incarEvalRows} rows from {v2.incarEvalPages} pages
          that feed no training row. The duplicate check (equal normalized
          prompts, or character 5-gram Jaccard &ge; {v2.dupThreshold}) dropped{" "}
          {v2.dupDropped} train rows and leaves 0 pairs. Every row below ran
          greedy with seeds 7, 17 and 27; local rows on one Modal H100.
          Flag rate is the share of replies a White Circle policy flagged
          (OpenRouter: seed 7 only). v2 scores below {v2.v1Threshold} on
          eval_860, so v1 stays the judged result.{" "}
          <a href={v2.adapter} target="_blank" rel="noreferrer">v2 adapter</a>
          {" · "}
          <a href={v2.dataset} target="_blank" rel="noreferrer">v2 data</a>
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Set</th>
                <th>Model</th>
                <th>task_success (mean)</th>
                <th>Flag rate</th>
              </tr>
            </thead>
            <tbody>
              {bySetThenModel(v2.means).map((row) => (
                <tr key={`${row.set}-${row.model}`}>
                  <td className="mono">{row.set}</td>
                  <td>{row.model}</td>
                  <td className="mono">{row.taskSuccess.toFixed(6)}</td>
                  <td className="mono">{row.flagRate.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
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
              {bySetThenModel(v2.perSeed).map((row) => (
                <tr key={`${row.set}-${row.model}-${row.seed}`}>
                  <td className="mono">{row.set}</td>
                  <td>{row.model}</td>
                  <td className="mono">{row.seed}</td>
                  <td className="mono">{row.taskSuccess.toFixed(6)}</td>
                  <td className="mono">{row.n}</td>
                  <td className="mono">
                    {row.flagged === null
                      ? "not scored"
                      : `${row.flagged} / ${row.scored}`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section id="method" className="section">
        <h2>Method</h2>
        <p className="section-lead">
          Voice behavior has to live in the weights. A long prompt can ask a
          chat model to sound human; the fine-tune has to beat that prompt on
          the same held-out calls.
        </p>
        <div className="stages">
          {method.stages.map((stage) => (
            <article className="stage" key={stage.name}>
              <h3>{stage.name}</h3>
              <p>{stage.body}</p>
            </article>
          ))}
        </div>
        <p className="rule">{method.scoreRule}</p>
      </section>

      <section id="examples" className="section">
        <h2>What a scored turn looks like</h2>
        <p className="section-lead">
          Illustrative score pairs from the project statement. The GPU numbers
          above are from the held-out SpokenWOZ + specials set, not these
          vignettes.
        </p>
        <div className="examples">
          {examples.map((ex) => (
            <article className="example" key={ex.heard}>
              <div className="example-head">
                <p>
                  <strong>Heard</strong> · {ex.heard}
                </p>
                <p>
                  <strong>Lookup</strong> · {ex.lookup}
                </p>
              </div>
              <div className="pair">
                <div className="pair-col">
                  <h4>
                    Chat agent
                    <span className="badge zero">score {ex.beforeScore}</span>
                  </h4>
                  <p className="quote">{ex.before}</p>
                </div>
                <div className="pair-col">
                  <h4>
                    SpeakLLM
                    <span className="badge one">score {ex.afterScore}</span>
                  </h4>
                  <p className="quote">{ex.after}</p>
                </div>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section id="limits" className="section">
        <h2>Limits, reuse, platforms</h2>
        <p className="section-lead">
          Judges want a clean writeup of what was measured and what was not.
          Team lead: {meta.teamLead}.
        </p>
        <h3
          style={{
            fontFamily: "var(--display)",
            letterSpacing: "-0.03em",
            marginBottom: "0.6rem",
          }}
        >
          What this run does not cover
        </h3>
        <ul className="list">
          {limits.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
        <h3
          style={{
            fontFamily: "var(--display)",
            letterSpacing: "-0.03em",
            margin: "1.5rem 0 0.6rem",
          }}
        >
          Builds on
        </h3>
        <ul className="list">
          {buildsOn.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
        <h3
          style={{
            fontFamily: "var(--display)",
            letterSpacing: "-0.03em",
            margin: "1.5rem 0 0.6rem",
          }}
        >
          Platforms used
        </h3>
        <ul className="list">
          <li>
            Modal (best-use track <span className="mono">modal</span>,
            workspace <span className="mono">bbvsbharat</span>): the v2 Halo
            1.3.0 LoRA SFT run (one H100, 68.8 min, 1,093 steps) and the 3-seed
            evals of base, v1 and v2 on both eval sets, about 3.08 H100 hours
            (roughly $12-15), plus CPU jobs for White Circle scoring. The
            deployed app <span className="mono">speakllm-ministral-demo</span>{" "}
            serves a Gradio inference demo on one L4 GPU.{" "}
            <a href={deploy.modal} target="_blank" rel="noreferrer">
              Live demo
            </a>
            .
          </li>
          <li>
            Nebius Token Factory (<span className="mono">nebius</span>):{" "}
            <span className="mono">zai-org/GLM-5.3-Flash</span> wrote the v2
            in-car dialogues, 217 calls, 319,402 prompt and 239,141 completion
            tokens.
          </li>
          <li>
            Firecrawl (<span className="mono">firecrawl</span>): scraped 78
            public-domain pages from energy.gov, afdc.energy.gov and nhtsa.gov
            plus their policy pages, about 160 credits.
          </li>
          <li>
            White Circle (<span className="mono">white-circle</span>): 4
            policies from <span className="mono">policies.json</span>, then
            7,308 scoring rows judged for the flag rate of base, v1, v2 and
            three OpenRouter models.
          </li>
          <li>
            OpenRouter (<span className="mono">openrouter</span>): three larger
            prompted models answered both eval sets, 3 seeds each, $1.66.
          </li>
          <li>
            AWS EC2 {meta.instance} ({meta.hardware}): Halo LoRA SFT training
            and the scoring of both sides of the judged v1 result, with the
            public Halo Blackwell image.
          </li>
          <li>
            Hugging Face: the adapters, the datasets, and this Space.
          </li>
        </ul>
      </section>

      <section id="deploy" className="section">
        <h2>Deploy and test</h2>
        <p className="section-lead">{deploy.note}</p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run it yourself (Halo image, one GPU)</th>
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
        <div className="stages">
          <article className="stage">
            <h3>Live voice demo</h3>
            <p>
              <a href={deploy.demo} target="_blank" rel="noreferrer">
                {deploy.demo.replace("https://", "").replace(/\/$/, "")}
              </a>
              , plus the Gradio demo on Modal:{" "}
              <a href={deploy.modal} target="_blank" rel="noreferrer">
                speakllm-ministral-demo
              </a>
              .
            </p>
          </article>
          <article className="stage">
            <h3>1. Hub model</h3>
            <p>
              Adapter card:{" "}
              <a href={deploy.model} target="_blank" rel="noreferrer">
                {deploy.model.replace("https://huggingface.co/", "")}
              </a>
              . Base checkpoint: <span className="mono">{deploy.base}</span>.
            </p>
          </article>
          <article className="stage">
            <h3>2. Local GPU test</h3>
            <p>
              <span className="mono">{deploy.pip}</span>, then load the LoRA
              with <span className="mono">PeftModel.from_pretrained</span> as in
              the root README / model card.
            </p>
          </article>
          <article className="stage">
            <h3>3. This Space</h3>
            <p>
              Public writeup:{" "}
              <a href={deploy.space} target="_blank" rel="noreferrer">
                {deploy.space.replace("https://", "")}
              </a>
              .
            </p>
          </article>
        </div>
        <p className="rule">
          Example input:{" "}
          <span className="mono">
            wait no is the red line late{"\n"}Lookup: 8 minutes
          </span>
          . Target style:{" "}
          <span className="mono">
            Yeah, um &lt;break time=&quot;300ms&quot;/&gt; so the red line is
            delayed 8 minutes.
          </span>
        </p>
      </section>

      <footer className="footer">
        <div>
          Reproduce smoke (CPU):{" "}
          <span className="mono">
            bash competition/speakllm/scripts/smoke_generate.sh
            data/speakllm-smoke
          </span>
        </div>
        <div>
          Train (GPU, Halo image):{" "}
          <span className="mono">
            bash competition/speakllm/scripts/train_sft.sh
          </span>
        </div>
        <div>
          Score (GPU, Halo image; downloads the eval file, generates, scores
          seeds 7/17/27):{" "}
          <span className="mono">
            bash competition/speakllm/scripts/eval_seeds.sh adapter
          </span>{" "}
          and <span className="mono">baseline</span>
        </div>
        <div>
          Data:{" "}
          <a href={deploy.dataset} target="_blank" rel="noreferrer">
            {deploy.dataset.replace("https://huggingface.co/", "")}
          </a>
        </div>
        <div>
          {meta.title} · {meta.track} · cutoff {meta.cutoff}
        </div>
      </footer>
    </div>
  )
}
