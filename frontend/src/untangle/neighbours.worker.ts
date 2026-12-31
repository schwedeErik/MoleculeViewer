/** Helper of layout.worker.ts: one member of the team that searches for neighbours. */
import { Member, type Answer, type Step } from './neighbours';

export type HelperRequest = { part: number; parts: number; step: Step };
export type HelperReply = { answer: Answer } | { error: string };

let member: Member | null = null;

self.onmessage = ({ data: { part, parts, step } }: MessageEvent<HelperRequest>) => {
  const send = (reply: HelperReply, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(reply, transfer);
  try {
    // A new search starts from scratch.
    if (step.step !== 'refine') member = new Member(part, parts);
    const { index, dist2 } = member!.work(step);
    send({ answer: { index, dist2 } }, [index.buffer, dist2.buffer]);
  } catch (e) {
    send({ error: e instanceof Error ? e.message : String(e) });
  }
};
