using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography.X509Certificates;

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

        /// <summary>
        /// Calculate the angle in Radians of the point (<paramref name="x"/>, <paramref name="y"/>) from the positive x axis.
        /// Automatically tracks gradient and Hessian through both inputs.
        /// </summary>
        /// <param name="y">The y coordinate</param>
        /// <param name="x">The x coordinate</param>
        /// <returns>A new GradVal containing the angle, in the range (-pi, pi]</returns>
        /// <remarks>Same argument order as Math.Atan2. At the origin the derivatives are NaN.</remarks>
        public static GradVal Atan2(GradVal y, GradVal x)
        {
            double a = y.Value, b = x.Value;
            double r2 = a * a + b * b;
            double r4 = r2 * r2;
            double twoAB = 2 * a * b;

            return GradVal.Chain2(y, x,
                Math.Atan2(a, b),
                b / r2, -a / r2,
                -twoAB / r4, twoAB / r4,
                (a * a - b * b) / r4);
        }

        /// <summary>
        /// Calculate the length of the hypotenuse, √(<paramref name="a"/>² + <paramref name="b"/>²).
        /// Automatically tracks gradient and Hessian through both inputs.
        /// </summary>
        /// <param name="a">First side length</param>
        /// <param name="b">Second side length</param>
        /// <returns>A new GradVal containing the hypotenuse length</returns>
        /// <remarks>At the origin the value is 0 but the derivatives are NaN.</remarks>
        public static GradVal Hypot(GradVal a, GradVal b)
        {
            double av = a.Value, bv = b.Value;
            double h = Math.Sqrt(av * av + bv * bv);
            double h3 = h * h * h;

            return GradVal.Chain2(a, b,
                h,
                av / h, bv / h,
                bv * bv / h3, av * av / h3,
                -av * bv / h3);
        }

        /// <summary>
        /// Calculate <paramref name="x"/> to the given <paramref name="power"/>.
        /// Automatically tracks gradient and Hessian.
        /// </summary>
        /// <remarks>This is a static wrapper for the member method GradVal.Pow(double) which performs the same function.</remarks>
        /// <param name="x">Value to raise</param>
        /// <param name="power">Power to raise <paramref name="x"/> to</param>
        /// <returns>A new GradVal containing <paramref name="x"/> to the <paramref name="power"/></returns>
        public static GradVal Pow(GradVal x, double power) => x.Pow(power);

        /// <summary>
        /// Calculate <paramref name="x"/> to the given <paramref name="power"/>, where the power is also a GradVal.
        /// Automatically tracks gradient and Hessian through both.
        /// </summary>
        /// <remarks>This is a static wrapper for the member method GradVal.Pow(GradVal) which performs the same function.</remarks>
        /// <param name="x">Value to raise</param>
        /// <param name="power">Power to raise <paramref name="x"/> to</param>
        /// <returns>A new GradVal containing <paramref name="x"/> to the <paramref name="power"/></returns>
        public static GradVal Pow(GradVal x, GradVal power) => x.Pow(power);

        /// <summary>
        /// Calculate the constant <paramref name="b"/> to the given <paramref name="power"/>.
        /// Automatically tracks gradient and Hessian.
        /// </summary>
        /// <param name="b">Constant base</param>
        /// <param name="power">Power to raise <paramref name="b"/> to</param>
        /// <returns>A new GradVal containing <paramref name="b"/> to the <paramref name="power"/></returns>
        /// <remarks>Derivatives are NaN for b &lt;= 0 since ln(b) isn't defined there, even if the value itself is</remarks>
        public static GradVal Pow(double b, GradVal power)
        {
            var exp = Math.Pow(b, power.Value);
            var ln = Math.Log(b);
            return power.Chain(exp, exp * ln, exp*ln*ln);
        }

        /// <summary>
        /// Static wrapper for GradVal.Exp().
        /// </summary>
        /// <param name="x">Value to Exp</param>
        /// <returns>A new GradVal containing the result of GradVal.Exp()</returns>
        public static GradVal Exp(GradVal x) =>
            x.Exp();

        /// <summary>
        /// Applies GradVal.Exp() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Exp</param>
        /// <returns>A new GradVector containing the result of GradVal.Exp() for each element</returns>
        public static GradVector Exp(GradVector vec) =>
            vec.Map(Exp);

        /// <summary>
        /// Static wrapper for GradVal.Log().
        /// </summary>
        /// <param name="x">Value to Log</param>
        /// <returns>A new GradVal containing the result of GradVal.Log()</returns>
        public static GradVal Log(GradVal x) =>
            x.Log();

        /// <summary>
        /// Applies GradVal.Log() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Log</param>
        /// <returns>A new GradVector containing the result of GradVal.Log() for each element</returns>
        public static GradVector Log(GradVector vec) =>
            vec.Map(Log);

        /// <summary>
        /// Static wrapper for GradVal.Log(double).
        /// </summary>
        /// <param name="x">Value to Log</param>
        /// <param name="b">Base of the logarithm</param>
        /// <returns>A new GradVal containing the result of GradVal.Log(double)</returns>
        public static GradVal Log(GradVal x, double b) =>
            x.Log(b);

        /// <summary>
        /// Applies GradVal.Log(double) across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Log</param>
        /// <param name="b">Base of the logarithm</param>
        /// <returns>A new GradVector containing the result of GradVal.Log(double) for each element</returns>
        public static GradVector Log(GradVector vec, double b) =>
            vec.Map(x => x.Log(b));

        /// <summary>
        /// Static wrapper for GradVal.Sqrt().
        /// </summary>
        /// <param name="x">Value to Sqrt</param>
        /// <returns>A new GradVal containing the result of GradVal.Sqrt()</returns>
        public static GradVal Sqrt(GradVal x) =>
            x.Sqrt();

        /// <summary>
        /// Applies GradVal.Sqrt() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Sqrt</param>
        /// <returns>A new GradVector containing the result of GradVal.Sqrt() for each element</returns>
        public static GradVector Sqrt(GradVector vec) =>
            vec.Map(Sqrt);

        /// <summary>
        /// Static wrapper for GradVal.Cbrt().
        /// </summary>
        /// <param name="x">Value to Cbrt</param>
        /// <returns>A new GradVal containing the result of GradVal.Cbrt()</returns>
        public static GradVal Cbrt(GradVal x) =>
            x.Cbrt();

        /// <summary>
        /// Applies GradVal.Cbrt() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Cbrt</param>
        /// <returns>A new GradVector containing the result of GradVal.Cbrt() for each element</returns>
        public static GradVector Cbrt(GradVector vec) =>
            vec.Map(Cbrt);

        /// <summary>
        /// Static wrapper for GradVal.Square().
        /// </summary>
        /// <param name="x">Value to Square</param>
        /// <returns>A new GradVal containing the result of GradVal.Square()</returns>
        public static GradVal Square(GradVal x) =>
            x.Square();

        /// <summary>
        /// Applies GradVal.Square() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Square</param>
        /// <returns>A new GradVector containing the result of GradVal.Square() for each element</returns>
        public static GradVector Square(GradVector vec) =>
            vec.Map(Square);

        /// <summary>
        /// Static wrapper for GradVal.Reciprocal().
        /// </summary>
        /// <param name="x">Value to Reciprocal</param>
        /// <returns>A new GradVal containing the result of GradVal.Reciprocal()</returns>
        public static GradVal Reciprocal(GradVal x) =>
            x.Reciprocal();

        /// <summary>
        /// Applies GradVal.Reciprocal() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Reciprocal</param>
        /// <returns>A new GradVector containing the result of GradVal.Reciprocal() for each element</returns>
        public static GradVector Reciprocal(GradVector vec) =>
            vec.Map(Reciprocal);

        /// <summary>
        /// Static wrapper for GradVal.Asin().
        /// </summary>
        /// <param name="x">Value to Asin</param>
        /// <returns>A new GradVal containing the result of GradVal.Asin()</returns>
        public static GradVal Asin(GradVal x) =>
            x.Asin();

        /// <summary>
        /// Applies GradVal.Asin() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Asin</param>
        /// <returns>A new GradVector containing the result of GradVal.Asin() for each element</returns>
        public static GradVector Asin(GradVector vec) =>
            vec.Map(Asin);

        /// <summary>
        /// Static wrapper for GradVal.Acos().
        /// </summary>
        /// <param name="x">Value to Acos</param>
        /// <returns>A new GradVal containing the result of GradVal.Acos()</returns>
        public static GradVal Acos(GradVal x) =>
            x.Acos();

        /// <summary>
        /// Applies GradVal.Acos() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Acos</param>
        /// <returns>A new GradVector containing the result of GradVal.Acos() for each element</returns>
        public static GradVector Acos(GradVector vec) =>
            vec.Map(Acos);

        /// <summary>
        /// Static wrapper for GradVal.Atan().
        /// </summary>
        /// <param name="x">Value to Atan</param>
        /// <returns>A new GradVal containing the result of GradVal.Atan()</returns>
        public static GradVal Atan(GradVal x) =>
            x.Atan();

        /// <summary>
        /// Applies GradVal.Atan() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Atan</param>
        /// <returns>A new GradVector containing the result of GradVal.Atan() for each element</returns>
        public static GradVector Atan(GradVector vec) =>
            vec.Map(Atan);

        /// <summary>
        /// Static wrapper for GradVal.Sinh().
        /// </summary>
        /// <param name="x">Value to Sinh</param>
        /// <returns>A new GradVal containing the result of GradVal.Sinh()</returns>
        public static GradVal Sinh(GradVal x) =>
            x.Sinh();

        /// <summary>
        /// Applies GradVal.Sinh() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Sinh</param>
        /// <returns>A new GradVector containing the result of GradVal.Sinh() for each element</returns>
        public static GradVector Sinh(GradVector vec) =>
            vec.Map(Sinh);

        /// <summary>
        /// Static wrapper for GradVal.Cosh().
        /// </summary>
        /// <param name="x">Value to Cosh</param>
        /// <returns>A new GradVal containing the result of GradVal.Cosh()</returns>
        public static GradVal Cosh(GradVal x) =>
            x.Cosh();

        /// <summary>
        /// Applies GradVal.Cosh() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Cosh</param>
        /// <returns>A new GradVector containing the result of GradVal.Cosh() for each element</returns>
        public static GradVector Cosh(GradVector vec) =>
            vec.Map(Cosh);

        /// <summary>
        /// Static wrapper for GradVal.Tanh().
        /// </summary>
        /// <param name="x">Value to Tanh</param>
        /// <returns>A new GradVal containing the result of GradVal.Tanh()</returns>
        public static GradVal Tanh(GradVal x) =>
            x.Tanh();

        /// <summary>
        /// Applies GradVal.Tanh() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Tanh</param>
        /// <returns>A new GradVector containing the result of GradVal.Tanh() for each element</returns>
        public static GradVector Tanh(GradVector vec) =>
            vec.Map(Tanh);

        /// <summary>
        /// Static wrapper for GradVal.Sigmoid().
        /// </summary>
        /// <param name="x">Value to Sigmoid</param>
        /// <returns>A new GradVal containing the result of GradVal.Sigmoid()</returns>
        public static GradVal Sigmoid(GradVal x) =>
            x.Sigmoid();

        /// <summary>
        /// Applies GradVal.Sigmoid() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Sigmoid</param>
        /// <returns>A new GradVector containing the result of GradVal.Sigmoid() for each element</returns>
        public static GradVector Sigmoid(GradVector vec) =>
            vec.Map(Sigmoid);

        /// <summary>
        /// Static wrapper for GradVal.Softplus().
        /// </summary>
        /// <param name="x">Value to Softplus</param>
        /// <returns>A new GradVal containing the result of GradVal.Softplus()</returns>
        public static GradVal Softplus(GradVal x) =>
            x.Softplus();

        /// <summary>
        /// Applies GradVal.Softplus() across the given Vector.
        /// </summary>
        /// <param name="vec">The Vector to Softplus</param>
        /// <returns>A new GradVector containing the result of GradVal.Softplus() for each element</returns>
        public static GradVector Softplus(GradVector vec) =>
            vec.Map(Softplus);
    }
}