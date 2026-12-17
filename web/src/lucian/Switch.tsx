// Lucian UX/UI Prompt #410 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#410
// One switch from the element's settings rows: the thumb stretches while pressed and springs across.
import "./lucian-410.css";

export function Switch({ label, checked, onChange, disabled, title }: {
  label: string; checked: boolean; onChange: (v: boolean) => void; disabled?: boolean; title?: string;
}) {
  return (
    <label className="ux u410-r" title={title}>
      <span>{label}</span>
      <input type="checkbox" role="switch" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <i className="u410-tr" aria-hidden="true"><b></b></i>
    </label>
  );
}
