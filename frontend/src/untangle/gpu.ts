/** What the computations on the graphics card share (gpuNeighbours.ts, gpuArranger.ts). They use WebGL 2, off the screen. */

/** Names of programs that imitate a graphics card on the processor, slower than doing without. */
const IMITATED = /swiftshader|llvmpipe|softpipe|software|basic render/i;

/** Throws when there is no graphics card that can write floats. */
export function openGpu(): WebGL2RenderingContext {
  const gl = new OffscreenCanvas(1, 1).getContext('webgl2', { antialias: false, depth: false, failIfMajorPerformanceCaveat: true });
  if (!gl?.getExtension('EXT_color_buffer_float') || !gl.getExtension('EXT_float_blend')) throw new Error('no WebGL 2 with floats');
  // Chrome gives an imitation even when asked not to.
  const name = gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info')?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER);
  if (IMITATED.test(name)) throw new Error(`no graphics card, only ${name}`);
  gl.disable(gl.DITHER);
  return gl;
}

/** Covers the whole target; to be drawn as one triangle. */
export const EVERYWHERE = `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }`;

/** Makes a program of each pair of vertex and fragment shader, all at the same time if the browser can. */
export function programs(gl: WebGL2RenderingContext, sources: [vertex: string, fragment: string][]): WebGLProgram[] {
  const made = sources.map((pair) => {
    const program = gl.createProgram()!;
    const shaders = pair.map((source, p) => {
      const shader = gl.createShader(p === 0 ? gl.VERTEX_SHADER : gl.FRAGMENT_SHADER)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
      return shader;
    });
    gl.linkProgram(program);
    return { program, shaders };
  });
  // Asking waits until it is done.
  for (const { program, shaders } of made) {
    if (gl.getProgramParameter(program, gl.LINK_STATUS)) continue;
    throw new Error(shaders.map((shader) => gl.getShaderInfoLog(shader)).join('') || gl.getProgramInfoLog(program) || 'shader');
  }
  return made.map(({ program }) => program);
}

/** A texture whose pixels are read one by one, optionally with ``data`` in it. */
export function texture(
  gl: WebGL2RenderingContext,
  internal: number,
  width: number,
  height: number,
  content?: { format: number; type: number; data: ArrayBufferView }
): WebGLTexture {
  const made = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, made);
  gl.texStorage2D(gl.TEXTURE_2D, 1, internal, width, height);
  if (content) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, content.format, content.type, content.data);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  return made;
}
