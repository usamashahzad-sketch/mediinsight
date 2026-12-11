export default function Logo({ size = 38 }: { size?: number }) {
  return (<svg width={size} height={size} viewBox="0 0 48 48" fill="none" aria-label="MediInsight logo">
    <defs><linearGradient id="lg" x1="6" y1="6" x2="42" y2="42"><stop stopColor="#1f8f78"/><stop offset="1" stopColor="#8b84c4"/></linearGradient></defs>
    <rect x="1.5" y="1.5" width="45" height="45" rx="14" fill="#fff" stroke="url(#lg)" strokeWidth="1.5"/>
    <path d="M24 10v6M24 32v6M10 24h6M32 24h6" stroke="url(#lg)" strokeWidth="2.6" strokeLinecap="round"/>
    <path d="M12 25h6l3-6 5 11 3-5h7" stroke="#23262b" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" opacity=".85"/>
    {[[24,10],[24,38],[10,24],[38,24]].map(([x,y],i)=><circle key={i} cx={x} cy={y} r="2.6" fill="url(#lg)"/>)}
  </svg>);
}
