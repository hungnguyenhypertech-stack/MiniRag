// Keeps one broken screen from blanking the whole app: the sidebar and the other screens still work.
import { Component, type ReactNode } from "react";

export class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="page card placeholder">
        <h2>Màn này gặp lỗi khi hiển thị</h2>
        <p className="muted">{this.state.error.message}</p>
        <button className="btn ghost" type="button" onClick={() => this.setState({ error: null })}>Thử lại</button>
      </div>
    );
  }
}
