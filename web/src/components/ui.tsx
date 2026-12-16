import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes } from "react";

type Variant = "primary" | "accent" | "secondary" | "danger" | "ghost";

// Pills, as in NoteMind's design: ink for the main action, vermilion for "go", outlines otherwise.
const variants: Record<Variant, string> = {
  primary: "bg-foreground text-background hover:bg-foreground/85",
  accent: "bg-accent text-accent-foreground hover:bg-accent/90",
  secondary: "border border-foreground/25 bg-surface hover:border-foreground",
  danger: "border border-foreground/25 bg-surface text-danger hover:border-danger hover:bg-danger-soft",
  ghost: "text-muted hover:text-foreground",
};

export function Button({
  variant = "primary",
  className = "",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button
      className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-full px-5 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${variants[variant]} ${className}`}
      {...props}
    />
  );
}

export function Input({ className = "", ...props }: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={`min-h-11 w-full rounded-xl border border-border bg-surface px-3.5 py-2.5 text-sm outline-none placeholder:text-muted focus:border-foreground focus:ring-2 focus:ring-foreground/10 ${className}`}
      {...props}
    />
  );
}

export function Select({ className = "", ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={`min-h-11 w-full rounded-xl border border-border bg-surface px-3 py-2.5 text-sm outline-none focus:border-foreground focus:ring-2 focus:ring-foreground/10 ${className}`}
      {...props}
    />
  );
}

export function Textarea({ className = "", ...props }: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return (
    <textarea
      className={`min-h-24 w-full rounded-xl border border-border bg-surface px-3.5 py-2.5 text-sm outline-none placeholder:text-muted focus:border-foreground focus:ring-2 focus:ring-foreground/10 ${className}`}
      {...props}
    />
  );
}

export function Label({ children, htmlFor }: { children: ReactNode; htmlFor: string }) {
  return (
    <label htmlFor={htmlFor} className="label-mono mb-1.5 block">
      {children}
    </label>
  );
}

export function Card({ children, className = "", as = "section" }: { children: ReactNode; className?: string; as?: "section" | "div" | "article" }) {
  const Tag = as;
  return <Tag className={`rounded-2xl border border-border bg-surface p-5 ${className}`}>{children}</Tag>;
}

export function Alert({ children, tone = "error" }: { children: ReactNode; tone?: "error" | "warning" | "info" | "success" }) {
  const tones = {
    error: "bg-danger-soft text-danger",
    warning: "bg-warning-soft text-warning",
    info: "bg-chip text-foreground",
    success: "bg-success-soft text-success",
  };
  return (
    <div role={tone === "error" ? "alert" : "status"} className={`rounded-xl px-3.5 py-2.5 text-sm ${tones[tone]}`}>
      {children}
    </div>
  );
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return <span role="status" aria-label={label} className="inline-block size-4 animate-spin rounded-full border-2 border-current border-r-transparent" />;
}

export function ProgressBar({ value, tone = "accent" }: { value: number; tone?: "accent" | "ink" }) {
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-chip" role="progressbar" aria-valuenow={Math.round(value)} aria-valuemin={0} aria-valuemax={100}>
      <div className={`h-full ${tone === "accent" ? "bg-accent" : "bg-foreground"} transition-all`} style={{ width: `${Math.min(100, Math.max(0, value))}%` }} />
    </div>
  );
}

/** Uppercase mono label in vermilion above a headline. */
export function Eyebrow({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <p className={`eyebrow ${className}`}>{children}</p>;
}

/** Rounded pill: "outline" for filters, "active" for the selected one, "tag" for traits. */
export function Chip({
  children,
  tone = "outline",
  className = "",
}: {
  children: ReactNode;
  tone?: "outline" | "active" | "tag" | "accent" | "danger" | "warning" | "success";
  className?: string;
}) {
  const tones = {
    outline: "border border-foreground/20 text-ink-soft",
    active: "bg-foreground text-background",
    tag: "bg-chip text-ink-soft",
    accent: "bg-accent font-mono uppercase tracking-[0.12em] text-accent-foreground text-[0.625rem]",
    danger: "bg-danger-soft text-danger font-medium",
    warning: "bg-warning-soft text-warning font-medium",
    success: "bg-success-soft text-success font-medium",
  };
  return <span className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs ${tones[tone]} ${className}`}>{children}</span>;
}

/** Hatched placeholder tile with an optional typewriter caption, in place of a photo. */
export function HatchTile({ caption, className = "", children }: { caption?: string; className?: string; children?: ReactNode }) {
  return (
    <div aria-hidden className={`hatch relative overflow-hidden ${className}`}>
      {children}
      {caption && <span className="tile-caption absolute bottom-2 left-2">{caption}</span>}
    </div>
  );
}

/** Two-column facts with hairlines: mono label above a bold value. */
export function InfoGrid({
  items,
  columns = 2,
  className = "",
}: {
  items: { label: string; value: ReactNode; dot?: boolean; tone?: "accent" | "success" | "warning" }[];
  columns?: 2 | 4;
  className?: string;
}) {
  const cols = columns === 4 ? "grid-cols-2 sm:grid-cols-4" : "grid-cols-2";
  const tone = { accent: "text-accent", success: "text-success", warning: "text-warning" };
  return (
    <dl className={`grid ${cols} overflow-hidden rounded-2xl border border-border bg-surface ${className}`}>
      {items.map(({ label, value, dot, tone: t }) => (
        <div key={label} className={`-mb-px -mr-px border-b border-r border-border p-3.5 ${dot ? "bg-surface-2" : ""}`}>
          <dt className="label-mono">{label}</dt>
          <dd className={`mt-1 flex items-center gap-1.5 text-sm font-semibold ${t ? tone[t] : ""}`}>
            {dot && <span aria-hidden className="size-1.5 rounded-full bg-amber" />}
            {value}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** Status dot always paired with a word (colour never carries meaning alone). */
export function StatusDot({ tone, label, pulse = false }: { tone: "danger" | "warning" | "success" | "muted"; label: string; pulse?: boolean }) {
  const bg = { danger: "bg-accent", warning: "bg-amber", success: "bg-success", muted: "bg-faint" }[tone];
  return (
    <span className="inline-flex items-center gap-1.5">
      <span aria-hidden className={`size-2 rounded-full ${bg} ${pulse ? "live-dot" : ""}`} />
      <span>{label}</span>
    </span>
  );
}

/** Section heading on public pages: eyebrow, display headline with an italic word, optional lead. */
export function SectionHead({ eyebrow, title, lead, id }: { eyebrow: string; title: ReactNode; lead?: ReactNode; id?: string }) {
  return (
    <div>
      <Eyebrow>{eyebrow}</Eyebrow>
      <h2 id={id} className="display mt-2 text-4xl sm:text-5xl">
        {title}
      </h2>
      {lead && <p className="mt-3 max-w-2xl leading-relaxed text-ink-soft">{lead}</p>}
    </div>
  );
}

/** Page heading for public pages. */
export function PageHead({ eyebrow, title, lead, children }: { eyebrow: string; title: ReactNode; lead?: ReactNode; children?: ReactNode }) {
  return (
    <header className="mx-auto max-w-6xl px-4 pb-10 pt-14 sm:px-6 sm:pt-20">
      <Eyebrow className="animate-rise">{eyebrow}</Eyebrow>
      <h1 className="display animate-rise mt-4 max-w-4xl text-5xl [animation-delay:60ms] sm:text-6xl lg:text-7xl">{title}</h1>
      {lead && <p className="animate-rise mt-5 max-w-2xl text-base leading-relaxed text-ink-soft [animation-delay:120ms] sm:text-lg">{lead}</p>}
      {children}
    </header>
  );
}

/** Empty state: dashed card with a serif line. */
export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-2xl border border-dashed border-faint p-8 text-center">
      <p className="display text-3xl">{title}</p>
      {children && <div className="mt-2 text-sm text-ink-soft">{children}</div>}
    </div>
  );
}
