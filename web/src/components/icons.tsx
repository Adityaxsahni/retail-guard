import type { SVGProps } from "react";

// Inline SVG icons (24px grid, stroke-based): no icon font or image requests.

type IconProps = SVGProps<SVGSVGElement>;

function Icon({ children, ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      width={24}
      height={24}
      {...props}
    >
      {children}
    </svg>
  );
}

export const ArrowRightIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M5 12h14M13 6l6 6-6 6" />
  </Icon>
);
export const ArrowLeftIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M19 12H5M11 6l-6 6 6 6" />
  </Icon>
);
export const MenuIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M4 7h16M4 12h16M4 17h16" />
  </Icon>
);
export const CloseIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M6 6l12 12M18 6 6 18" />
  </Icon>
);
export const CameraIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M3 8.5A1.5 1.5 0 0 1 4.5 7h2.2L8.5 4.5h7L17.3 7h2.2A1.5 1.5 0 0 1 21 8.5v9a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 17.5z" />
    <circle cx="12" cy="13" r="3.5" />
  </Icon>
);
export const CctvIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M3 7.5 15.5 4l2 6.5L5 14z" />
    <path d="M17 8.5 21 7.5M9 13.2 10 17H5M5 15v4" />
  </Icon>
);
export const PoseIcon = (p: IconProps) => (
  <Icon {...p}>
    <circle cx="12" cy="4.5" r="2" />
    <path d="M12 7v6.5M12 13.5 8.5 20M12 13.5l3.5 6.5M6 10.5l6-2 6 2" />
  </Icon>
);
export const CartIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M3 4h2.5l2.2 11h10.6L20.5 7H7" />
    <circle cx="9" cy="19" r="1.4" />
    <circle cx="17" cy="19" r="1.4" />
  </Icon>
);
export const LockIcon = (p: IconProps) => (
  <Icon {...p}>
    <rect x="5" y="10.5" width="14" height="9.5" rx="2" />
    <path d="M8 10.5V7.5a4 4 0 0 1 8 0v3" />
  </Icon>
);
export const UnlockIcon = (p: IconProps) => (
  <Icon {...p}>
    <rect x="5" y="10.5" width="14" height="9.5" rx="2" />
    <path d="M8 10.5V7.5a4 4 0 0 1 7.7-1.5" />
  </Icon>
);
export const ClipIcon = (p: IconProps) => (
  <Icon {...p}>
    <rect x="3" y="5" width="18" height="14" rx="2" />
    <path d="m10 9 5 3-5 3z" />
  </Icon>
);
export const ChatIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12Z" />
    <path d="M8.5 11h7M8.5 14h4" />
  </Icon>
);
export const SearchIcon = (p: IconProps) => (
  <Icon {...p}>
    <circle cx="10.5" cy="10.5" r="6" />
    <path d="m15 15 5 5" />
  </Icon>
);
export const PulseIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M3 12h4l2-5 4 10 2-5h6" />
  </Icon>
);
export const EyeOffIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M3 3l18 18M10.6 6.2A9.6 9.6 0 0 1 12 6c5 0 8.5 4.5 9.5 6-.5.8-1.6 2.2-3.2 3.5M6.4 7.9C4.6 9.2 3.2 11 2.5 12c1 1.5 4.5 6 9.5 6 1.5 0 2.9-.4 4.1-1" />
  </Icon>
);
export const PersonIcon = (p: IconProps) => (
  <Icon {...p}>
    <circle cx="12" cy="8" r="3.5" />
    <path d="M5 20c1-4 3.8-6 7-6s6 2 7 6" />
  </Icon>
);
export const ShieldIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M12 3 19 6v5.5c0 4.6-3 8.1-7 9.5-4-1.4-7-4.9-7-9.5V6z" />
    <path d="m9 12 2 2 4-4" />
  </Icon>
);
export const DatabaseIcon = (p: IconProps) => (
  <Icon {...p}>
    <ellipse cx="12" cy="6" rx="7" ry="2.5" />
    <path d="M5 6v12c0 1.4 3.1 2.5 7 2.5s7-1.1 7-2.5V6M5 12c0 1.4 3.1 2.5 7 2.5s7-1.1 7-2.5" />
  </Icon>
);
export const BoltIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M13 3 5 13.5h6L10 21l8-10.5h-6z" />
  </Icon>
);
export const ListIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M9 6h11M9 12h11M9 18h11" />
    <circle cx="4.5" cy="6" r="1" />
    <circle cx="4.5" cy="12" r="1" />
    <circle cx="4.5" cy="18" r="1" />
  </Icon>
);
export const TillIcon = (p: IconProps) => (
  <Icon {...p}>
    <rect x="4" y="11" width="16" height="9" rx="1.5" />
    <path d="M7 11V5h10v6M9 8h6M8 15h2M12 15h4" />
  </Icon>
);
export const GaugeIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M4 17a8 8 0 1 1 16 0" />
    <path d="m12 17 4-5" />
  </Icon>
);
export const SlidersIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" />
    <circle cx="16" cy="6" r="2" />
    <circle cx="10" cy="12" r="2" />
    <circle cx="18" cy="18" r="2" />
  </Icon>
);
export const HomeIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M4 11 12 4l8 7v9h-5v-6H9v6H4z" />
  </Icon>
);
export const LanguageIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M4 5h9M8.5 3v2M6 5c0 4 3 7 6 8M11 5c-.5 3.5-3 6.5-6.5 8" />
    <path d="m13 21 4-9 4 9M14.5 18h5" />
  </Icon>
);
export const CheckIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="m5 12.5 4.5 4.5L19 7.5" />
  </Icon>
);
export const SignOutIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M14 4h4a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-4M10 16l-4-4 4-4M6 12h10" />
  </Icon>
);

export function Logo({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true" className={className} width={28} height={28}>
      <rect width="32" height="32" rx="9" fill="#1c1b17" />
      <path d="M16 6.5 24 9.6v5.9c0 5.3-3.4 9.1-8 10.6-4.6-1.5-8-5.3-8-10.6V9.6z" fill="none" stroke="#f6f1e7" strokeWidth="2.2" strokeLinejoin="round" />
      <circle cx="16" cy="15.5" r="2.6" fill="#c8391c" />
    </svg>
  );
}

/** A stick figure from 17 keypoints, as the pose model sees a shopper (no face landmarks). */
export function SkeletonFigure({ className = "", reach = false }: { className?: string; reach?: boolean }) {
  const J = reach
    ? { h: [50, 16], n: [50, 28], ls: [40, 31], rs: [60, 31], le: [36, 46], re: [62, 46], lw: [42, 58], rw: [57, 60], lh: [43, 60], rh: [57, 60], lk: [42, 78], rk: [59, 78], la: [41, 95], ra: [61, 95] }
    : { h: [50, 16], n: [50, 28], ls: [40, 31], rs: [60, 31], le: [34, 46], re: [66, 46], lw: [31, 60], rw: [70, 59], lh: [43, 60], rh: [57, 60], lk: [42, 78], rk: [59, 78], la: [41, 95], ra: [61, 95] };
  const bones: [keyof typeof J, keyof typeof J][] = [
    ["n", "ls"], ["n", "rs"], ["ls", "le"], ["le", "lw"], ["rs", "re"], ["re", "rw"], ["ls", "lh"], ["rs", "rh"], ["lh", "rh"], ["lh", "lk"], ["lk", "la"], ["rh", "rk"], ["rk", "ra"], ["h", "n"],
  ];
  return (
    <svg viewBox="0 0 100 104" aria-hidden="true" className={className}>
      {bones.map(([a, b]) => (
        <line key={a + b} x1={J[a][0]} y1={J[a][1]} x2={J[b][0]} y2={J[b][1]} stroke="#1c1b17" strokeWidth="2.2" strokeLinecap="round" />
      ))}
      <circle cx={J.h[0]} cy={J.h[1]} r="7.5" fill="#cfc7b3" stroke="#1c1b17" strokeWidth="1.6" strokeDasharray="2 2" />
      {Object.entries(J)
        .filter(([k]) => k !== "h")
        .map(([k, [x, y]]) => (
          <circle key={k} cx={x} cy={y} r={reach && (k === "lw" || k === "rw") ? 3.4 : 2.4} fill={reach && (k === "lw" || k === "rw") ? "#c8391c" : "#fefdf9"} stroke="#1c1b17" strokeWidth="1.4" />
        ))}
    </svg>
  );
}
