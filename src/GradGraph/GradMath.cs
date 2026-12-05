using System;
using System.Collections.Generic;
using System.Linq;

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
        /// Applies the chain rule for a bivariate function with value f, first derivatives dfa and dfb, and second derivative dfaa, dfbb, dfab.
        /// Two allocations.
        /// </summary>
        /// <param name="a">Left value of the function to be chained</param>
        /// <param name="b">Right value of the function to be chained</param>
        /// <param name="f">The output value of the bivariate function</param>
        /// <param name="dfa">Value of the derivative of f with respect to <paramref name="a"/></param>
        /// <param name="dfb">Value of the derivative of f with respect to <paramref name="b"/></param>
        /// <param name="dfaa">Value of the second derivative of f with respect to <paramref name="a"/> and <paramref name="a"/></param>
        /// <param name="dfbb">Value of the second derivative of f with respect to <paramref name="b"/> and <paramref name="b"/></param>
        /// <param name="dfab">Value of the second derivative of f with respect to <paramref name="a"/> and <paramref name="b"/></param>
        /// <returns>A new GradVal instance containing the correct value, gradient, and hessian.</returns>
        public static GradVal Chain2(GradVal a, GradVal b, double f, double dfa, double dfb, double dfaa, double dfbb, double dfab) =>
            GradVal.Chain2(a, b, f, dfa, dfb, dfaa, dfbb, dfab);

        /// <summary>
        /// Apply a custom univariate function to the given GradValue.
        /// Maintains gradient and Hessian through the partials calculated in the function.
        /// </summary>
        /// <typeparam name="TFunc">Custom IGradFunc1 function type</typeparam>
        /// <param name="function">Custom univariate function that sets the output, first, and second derivative given a double value</param>
        /// <param name="val">Value to be passed through the custom function</param>
        /// <returns>New GradVal with exact gradient and Hessian carried through</returns>
        public static GradVal Apply<TFunc>(TFunc function, GradVal val) where TFunc : struct, IGradFunc1
        {
            Span<double> buffer = stackalloc double[3];
            var partials = new Partials1(buffer);

            function.Evaluate(val.Value, partials);
            return GradVal.Chain(val, partials);
        }

        /// <summary>
        /// Apply a custom bivariate function to the given GradValues.
        /// Maintains gradients and Hessians through the partials calculated in the function.
        /// </summary>
        /// <typeparam name="TFunc">Custom IGradFunc2 function type</typeparam>
        /// <param name="function">Custom bivariate function that sets the output, first, and second derivatives given two double values</param>
        /// <param name="a">First value to be passed through the custom function</param>
        /// <param name="b">Second value to be passed through the custom function</param>
        /// <returns>New GradVal with exact gradient and Hessian carried through</returns>
        public static GradVal Apply<TFunc>(TFunc function, GradVal a, GradVal b) where TFunc : struct, IGradFunc2
        {
            Span<double> buffer = stackalloc double[6];
            var partials = new Partials2(buffer);
            
            function.Evaluate(a.Value, b.Value, partials);
            return GradVal.Chain2(a, b, partials);  // Chain2 should take care of constants an such
        }

        /// <summary>
        /// Apply a custom N-variate function to the given GradValues.
        /// Maintains gradients and Hessians through the partials calculated in the function.
        /// </summary>
        /// <typeparam name="TFunc">Custom IGradFuncN function type</typeparam>
        /// <param name="function">Custom N-variate function that sets the output, first, and second derivatives given N double values</param>
        /// <param name="vals">Span of values to be passed through the custom function</param>
        /// <returns>New GradVal with exact gradient and Hessian carried through</returns>
        public static GradVal Apply<TFunc>(TFunc function, ReadOnlySpan<GradVal> vals) where TFunc : struct, IGradFuncN
        {
            var length = 0;
            var inputCount = vals.Length;
            Span<double> doubles = inputCount <= 256 ? stackalloc double[inputCount] : new double[inputCount];

            for (int i = 0; i < vals.Length; i++)
            {
                // Constants are fine so 0 is fine
                if (length != 0 && vals[i].Length != 0 && vals[i].Length != length) throw new ArgumentException($"Cannot operate on different input dimensions {length} and {vals[i].Length}");
                if (length == 0 && vals[i].Length != 0) length = vals[i].Length;
                doubles[i] = vals[i].Value;
            }

            // Space for f, df (size of input space), and d2f (input space squared)
            int size = 1 + inputCount + inputCount * inputCount;    // So we don't overflow the stack
            Span<double> buffer = size <= 256 ? stackalloc double[size] : new double[size];
            
            PartialsN partials = new PartialsN(buffer.Slice(0, 1), buffer.Slice(1, inputCount), buffer.Slice(1 + inputCount), inputCount, length);

            function.Evaluate(doubles, partials);

            return GradVal.ChainN(vals, partials);
        }

        /// <summary>
        /// Apply a custom N-variate function to the given GradValues.
        /// Maintains gradients and Hessians through the partials calculated in the function.
        /// </summary>
        /// <typeparam name="TFunc">Custom IGradFuncN function type</typeparam>
        /// <param name="function">Custom N-variate function that sets the output, first, and second derivatives given N double values</param>
        /// <param name="vals">Vector of values to be passed through the custom function</param>
        /// <returns>New GradVal with exact gradient and Hessian carried through</returns>
        public static GradVal Apply<TFunc>(TFunc function, GradVector vals) where TFunc : struct, IGradFuncN =>
            Apply(function, vals.Span);
        
        /// <summary>
        /// Apply a custom N-variate function to the given GradValues.
        /// Maintains gradients and Hessians through the partials calculated in the function.
        /// </summary>
        /// <typeparam name="TFunc">Custom IGradFuncN function type</typeparam>
        /// <param name="function">Custom N-variate function that sets the output, first, and second derivatives given N double values</param>
        /// <param name="vals">Values to be passed through the custom function</param>
        /// <returns>New GradVal with exact gradient and Hessian carried through</returns>
        public static GradVal Apply<TFunc>(TFunc function, params GradVal[] vals) where TFunc : struct, IGradFuncN =>
            Apply(function, (ReadOnlySpan<GradVal>)vals);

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