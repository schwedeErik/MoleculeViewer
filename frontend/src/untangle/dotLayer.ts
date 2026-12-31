/**
 * Draws the dots of the overlay on the graphics card, for views with so many that the
 * canvas of overlay.ts would be too slow. Lines, rings and marked dots stay there.
 */

const VERTEX = `
precision highp float;
attribute vec2 a_from;
attribute vec2 a_to;
attribute float a_size;
uniform float u_moved;
uniform vec2 u_scale;
uniform vec2 u_shift;
uniform float u_base;
varying float v_size;
void main() {
  gl_Position = vec4(mix(a_from, a_to, u_moved) * u_scale + u_shift, 0.0, 1.0);
  v_size = a_size * u_base;
  // One pixel more for the soft edge.
  gl_PointSize = v_size + 1.0;
}`;
const FRAGMENT = `
precision mediump float;
uniform vec4 u_color;
varying float v_size;
void main() {
  float d = length(gl_PointCoord - 0.5) * (v_size + 1.0);
  gl_FragColor = u_color * clamp(0.5 * v_size + 0.5 - d, 0.0, 1.0);
}`;

/** One group of dots, in the order they are to be drawn. */
export type DotGroup = {
  group: number;
  /** "#rrggbb" */
  color: string;
  opacity: number;
  /** How far the dots are on their way, from 0 (map) to 1 (rearranged). */
  moved: number;
};

export class DotLayer {
  readonly canvas = document.createElement('canvas');
  private readonly gl: WebGLRenderingContext;
  private readonly program: WebGLProgram;
  private readonly buffers: Record<'a_from' | 'a_to' | 'a_size', WebGLBuffer>;
  /** Positions are kept relative to this one, as the graphics card has fewer digits. */
  private origin: [number, number] = [0, 0];
  /** Dots of each group, which lie one group after another in the buffers. */
  private members: number[][] = [];
  private count = 0;

  /** Throws when the browser cannot provide it. */
  constructor() {
    const gl = this.canvas.getContext('webgl', { antialias: false, premultipliedAlpha: true });
    if (!gl) throw new Error('no WebGL');
    this.gl = gl;
    const program = gl.createProgram()!;
    for (const [type, source] of [
      [gl.VERTEX_SHADER, VERTEX],
      [gl.FRAGMENT_SHADER, FRAGMENT]
    ] as const) {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? 'shader');
    gl.useProgram(program);
    this.program = program;
    this.buffers = { a_from: gl.createBuffer()!, a_to: gl.createBuffer()!, a_size: gl.createBuffer()! };
    for (const [name, buffer] of Object.entries(this.buffers)) {
      const place = gl.getAttribLocation(program, name);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.enableVertexAttribArray(place);
      gl.vertexAttribPointer(place, name === 'a_size' ? 1 : 2, gl.FLOAT, false, 0, 0);
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  get lost(): boolean {
    return this.gl.isContextLost();
  }

  setDots(members: number[][], from: Float32Array, sizes: Float32Array) {
    this.members = members;
    this.count = sizes.length;
    this.origin = [from[0], from[1]];
    this.fill('a_from', from);
    const out = new Float32Array(this.count);
    let at = 0;
    for (const of of members) for (const i of of) out[at++] = sizes[i];
    this.upload('a_size', out, this.gl.STATIC_DRAW);
  }

  setTargets(to: Float32Array) {
    this.fill('a_to', to);
  }

  /** ``x`` and ``y``: factor and offset from map coordinates to CSS pixels. */
  draw(width: number, height: number, dpr: number, x: [number, number], y: [number, number], base: number, groups: DotGroup[]) {
    const { gl, canvas, program, origin, members } = this;
    const [w, h] = [Math.round(width * dpr), Math.round(height * dpr)];
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const at = (name: string) => gl.getUniformLocation(program, name);
    gl.uniform2f(at('u_scale'), (2 * x[0]) / width, (-2 * y[0]) / height);
    gl.uniform2f(at('u_shift'), (2 * (x[0] * origin[0] + x[1])) / width - 1, 1 - (2 * (y[0] * origin[1] + y[1])) / height);
    gl.uniform1f(at('u_base'), base * dpr);
    const first: number[] = [];
    members.reduce((sum, of, g) => ((first[g] = sum), sum + of.length), 0);
    const [color, moved] = [at('u_color'), at('u_moved')];
    for (const { group, color: hex, opacity, moved: t } of groups) {
      const rgb = parseInt(hex.slice(1), 16);
      gl.uniform4f(
        color,
        (((rgb >> 16) & 255) / 255) * opacity,
        (((rgb >> 8) & 255) / 255) * opacity,
        ((rgb & 255) / 255) * opacity,
        opacity
      );
      gl.uniform1f(moved, t);
      gl.drawArrays(gl.POINTS, first[group], members[group].length);
    }
  }

  destroy() {
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
    this.canvas.remove();
  }

  private fill(name: 'a_from' | 'a_to', places: Float32Array) {
    const out = new Float32Array(2 * this.count);
    let at = 0;
    for (const of of this.members) {
      for (const i of of) {
        out[at++] = places[2 * i] - this.origin[0];
        out[at++] = places[2 * i + 1] - this.origin[1];
      }
    }
    this.upload(name, out, this.gl.DYNAMIC_DRAW);
  }

  private upload(name: 'a_from' | 'a_to' | 'a_size', data: Float32Array, use: number) {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.buffers[name]);
    this.gl.bufferData(this.gl.ARRAY_BUFFER, data, use);
  }
}
