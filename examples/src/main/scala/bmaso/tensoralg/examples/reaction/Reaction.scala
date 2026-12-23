package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*

/** What a cell's reaction formulas can use: its two amounts and its position. */
final case class Cell(u: Scalar[F32], v: Scalar[F32], x: Scalar[I32], y: Scalar[I32])

/** How two fields react at each cell: each field's rate of change apart from diffusion, as a
  * formula of the [[Cell]]. The engine adds diffusion and takes forward Euler steps, so a
  * reaction is all that differs between models.
  */
trait Reaction:

  /** A short name, for printing. */
  def name: String

  /** The rate of change of `u` at the cell, apart from diffusion. */
  def du(c: Cell): Scalar[F32]

  /** The rate of change of `v` at the cell, apart from diffusion. */
  def dv(c: Cell): Scalar[F32]

end Reaction

object Reaction:

  /** No reaction: the fields only diffuse. */
  case object Inert extends Reaction:
    val name: String               = "inert"
    def du(c: Cell): Scalar[F32] = c.u * 0
    def dv(c: Cell): Scalar[F32] = c.v * 0

  /** Gray–Scott's reaction, `U + 2V → 3V`, with `U` fed in at rate `feed` and `V` removed at
    * rate `feed + kill`:
    *
    * {{{
    * du = −u·v² + feed·(1 − u)
    * dv =  u·v² − (feed + kill)·v
    * }}}
    *
    * Where there is no `V`, `u` settles at 1. Where some is, it feeds on `U` and grows, and
    * `U` diffusing in faster than `V` diffuses out is what makes spots and stripes form.
    */
  final case class GrayScott(feed: Double, kill: Double) extends Reaction:
    val name: String = "Gray–Scott"
    def du(c: Cell): Scalar[F32] = c.u * c.v * c.v * -1 + (c.u * -feed + feed)
    def dv(c: Cell): Scalar[F32] = c.u * c.v * c.v - c.v * (feed + kill)

end Reaction
