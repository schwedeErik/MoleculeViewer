/** Helper of layout.worker.ts: one member of the team that searches for neighbours. */
import { Member, type Answer, type Step } from './neighbours';

export type HelperRequest = { part: number; parts: number; step: Step };
export type HelperReply = { answer: Answer } | { error: string };

let member: Member | null = null;

self.onmessage = ({ data: { part, parts, step } }: MessageEvent<HelperRequest>) => {
  let reply: HelperReply;
  try {
    // A new search starts from scratch.
    if (step.step === 'start') member = new Member(part, parts);
    reply = { answer: member!.work(step) };
  } catch (e) {
    reply = { error: e instanceof Error ? e.message : String(e) };
  }
  (self as unknown as Worker).postMessage(reply);
};
