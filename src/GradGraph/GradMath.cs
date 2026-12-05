using System;
using System.Collections.Generic;
using System.Linq;
using MathNet.Numerics.LinearAlgebra;

namespace GradGraph
{
    /// <summary>
    /// Static math functions for GradVals and GradVectors, such as Dot and Sin, that carry the gradient and Hessian through.
    /// Also includes Chain for defining your own functions and InputSize for checking input dimensions.
    /// </summary>
    public static class GradMath
    {
        /// <summary>
        /// Calculates the dod product between two Vectors
        /// </summary>
        /// <param name="a">First Vector</param>
        /// <param name="b">Second Vector</param>
        /// <returns>a*b where * is the dot product</returns>
        /// <exception cref="ArgumentException">Thrown if the two vectors are not of the same size or not the same input space</exception>
        public static GradVal Dot(GradVector a, GradVector b) =>
            GradVal.Dot(a.Span, b.Span, a.InputLength != 0 ? a.InputLength : b.InputLength);

        /// <summary>
        /// Get the size of the input of the given values.
        /// i.e. The number of values each non-constant element depends on.
        /// </summary>
        /// <param name="values">The GradVals to get input size from</param>
        /// <returns>0 if all values are constant, otherwise input size</returns>
        /// <exception cref="ArgumentException">Thrown when <paramref name="values"/> contains mixed input dimensions</exception>
        public static int InputSize(IEnumerable<GradVal> values)
        {
            // Pull out all the distinct sizes to make sure they haven't mixed input dims
            var sizes = values.Select(val => val.Length).Where(size => size != 0).Distinct().ToArray();
            if (sizes.Length > 1) throw new ArgumentException($"Elements depend on different numbers of inputs: {string.Join(", ", sizes)}");
            return sizes.Length == 0 ? 0 : sizes[0];
        }

        /// <summary>
        /// Calculate the result of a scalar function including the value, gradient, and Hessian.
        /// Creates a new GradVal, so the passed GradVal stays intact and accurate.
        /// </summary>
        /// <remarks>This is a static wrapper for the member method GradVal.Chain() which performs the same function.</remarks>
        /// <param name="val">The value to pass through the function.</param>
        /// <param name="f">The result of passing <paramref name="val"/> through the function.</param>
        /// <param name="df">The result of passing <paramref name="val"/> through the first derivative of <paramref name="f"/></param>
        /// <param name="d2f">The result of passing <paramref name="val"/> through the second derivative of <paramref name="f"/></param>
        /// <returns>A new GradVal with the value, gradient, and Hessian fully calculated.</returns>
        public static GradVal Chain(GradVal val, double f, double df, double d2f) =>
            val.Chain(f, df, d2f);

        /// <summary>
        /// Calculate Sin in Radians.
        /// Automatically tracks gradient and Hessian.
        /// </summary>
        /// <param name="val">Value to Sin</param>
        /// <returns>A new GradVal containing the Sined value</returns>
        public static GradVal Sin(GradVal val) =>
            val.Sin();

        /// <summary>
        /// Calculate the Sin in Radians across the given Vector.
        /// Automatically tracking gradient and Hessian.
        /// Clones the values to a new GradVector and GradVals.
        /// </summary>
        /// <param name="vec">The Vector to be used to calculate the new GradVals.</param>
        /// <returns>A new GradVector containing new GradVals that contain the resulting Sin and associated derivs.</returns>
        public static GradVector Sin(GradVector vec) =>
            vec.Map(Sin);

        /// <summary>
        /// Calculate Cos in Radians.
        /// Automatically tracks gradient and Hessian.
        /// </summary>
        /// <param name="val">Value to Cos</param>
        /// <returns>A new GradVal containing the Cosined value</returns>
        public static GradVal Cos(GradVal val) =>
            val.Cos();

        /// <summary>
        /// Calculate the Cos in Radians across the given Vector.
        /// Automatically tracking gradient and Hessian.
        /// Clones the values to a new GradVector and GradVals.
        /// </summary>
        /// <param name="vec">The Vector to be used to calculate the new GradVals.</param>
        /// <returns>A new GradVector containing new GradVals that contain the resulting Cos and associated derivs.</returns>
        public static GradVector Cos(GradVector vec) =>
            vec.Map(Cos);
        
        /// <summary>
        /// Calculate Tan in Radians.
        /// Automatically tracks gradient and Hessian.
        /// </summary>
        /// <param name="val">Value to Tan</param>
        /// <returns>A new GradVal containing the Tangent value</returns>
        public static GradVal Tan(GradVal val) =>
            val.Tan();

        /// <summary>
        /// Calculate the Tan in Radians across the given Vector.
        /// Automatically tracking gradient and Hessian.
        /// Clones the values to a new GradVector and GradVals.
        /// </summary>
        /// <param name="vec">The Vector to be used to calculate the new GradVals.</param>
        /// <returns>A new GradVector containing new GradVals that contain the resulting Tan and associated derivs.</returns>
        public static GradVector Tan(GradVector vec) =>
            vec.Map(Tan);
    }
}