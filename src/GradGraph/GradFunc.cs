

using System;

namespace GradGraph
{

    /// <summary>
    /// A container for holding the output value and both
    /// first and second derivatives of a univariate function.
    /// </summary>
    public readonly ref struct Partials1
    {
        /// <summary>
        /// The output value, first, and second derivative of a function.
        /// </summary>
        private readonly Span<double> _vals;

        internal Partials1(Span<double> valBuffer) =>
            _vals = valBuffer;

        internal double Value => _vals[0];
        internal double FirstDeriv => _vals[1];
        internal double SecondDeriv => _vals[2];

        /// <summary>
        /// Set the output value.
        /// </summary>
        /// <param name="newValue">The output value of the related function.</param>
        public void SetValue(double newValue) =>
            _vals[0] = newValue;

        /// <summary>
        /// Set the first derivative.
        /// </summary>
        /// <param name="df">The first derivative of the related function.</param>
        public void SetFirstDeriv(double df) =>
            _vals[1] = df;

        /// <summary>
        /// Set the second derivative.
        /// </summary>
        /// <param name="d2f">The second derivative of the related function.</param>
        public void SetSecondDeriv(double d2f) =>
            _vals[2] = d2f;
    }

    /// <summary>
    /// A container for holding the output value and all 5
    /// first and second partial derivatives of a bivariate function.
    /// </summary>
    public readonly ref struct Partials2
    {
        /// <summary>
        /// The output value, first, and second derivative of a function.
        /// </summary>
        private readonly Span<double> _vals;

        internal Partials2(Span<double> valBuffer) =>
            _vals = valBuffer;

        internal double Value => _vals[0];
        internal ReadOnlySpan<double> FirstDerivs => _vals.Slice(1, 2);
        internal ReadOnlySpan<double> SecondDeriv => _vals.Slice(3, 3);

        /// <summary>
        /// Set the output value.
        /// </summary>
        /// <param name="newValue">The output value of the related function.</param>
        public void SetValue(double newValue) =>
            _vals[0] = newValue;

        /// <summary>
        /// Set the first derivatives
        /// </summary>
        /// <param name="fa">The first derivative of the related function with respect to the first input</param>
        /// <param name="fb">The first derivative of the related function with respect to the second input</param>
        public void SetFirstDerivs(double fa, double fb) =>
            (_vals[1], _vals[2]) = (fa, fb);

        /// <summary>
        /// Set the second derivative.
        /// </summary>
        /// <param name="faa">The second derivative of the related function with respect to the first input twice</param>
        /// <param name="fbb">The second derivative of the related function with respect to the second input twice</param>
        /// <param name="fab">The second derivative of the related function with respect to the first and second input</param>
        public void SetSecondDerivs(double faa, double fbb, double fab) =>
            (_vals[3], _vals[4], _vals[5]) = (faa, fbb, fab);
    }

    /// <summary>
    /// A container for holding the output value and all N
    /// first and NxN second partial derivatives of an N-variate function.
    /// </summary>
    public readonly ref struct PartialsN
    {
        private readonly Span<double> _f, _df, _d2f;

        /// <summary>
        /// Input space dimension of the function outputting this PartialsN.
        /// </summary>
        public int InputCount {get;}

        /// <summary>
        /// Input space dimension of the GradVals being passed to this function.
        /// </summary>
        public int Length {get;}
        
        internal PartialsN(Span<double> f, Span<double> df, Span<double> d2f, int inputCount, int length)
        {
            _f = f;
            _df = df;
            _d2f = d2f;
            InputCount = inputCount;
            Length = length;
        }

        internal double Value => _f[0];
        internal ReadOnlySpan<double> FirstDerivs => _df;
        internal ReadOnlySpan<double> SecondDerivs => _d2f;

        /// <summary>
        /// Set the output value of the function.
        /// </summary>
        /// <param name="f">Output value.</param>
        public void SetValue(double f) =>
            _f[0] = f;

        /// <summary>
        /// Set the first partial derivative of the function with respect to the <paramref name="i"/>th input.
        /// </summary>
        /// <param name="i">Index of the input variable to derive with respect to.</param>
        /// <param name="value">Value of the first partial derivative.</param>
        public void SetFirstDeriv(int i, double value) =>
            _df[i]=value;

        /// <summary>
        /// Set the second partial derivative of the function with respect to the <paramref name="i"/>th and <paramref name="j"/>th inputs.
        /// </summary>
        /// <param name="i">Index of the first input variable to derive with respect to.</param>
        /// <param name="j">Index of the second input variable to derive with respect to.</param>
        /// <param name="value">Value of the second partial derivative.</param>
        public void SetSecondDeriv(int i, int j, double value) =>
            _d2f[i * InputCount + j] = _d2f[j * InputCount + i] = value;
    }

    /// <summary>
    /// Describes the behaviour of a function through the GradGraph.
    /// </summary>
    public interface IGradFunc1
    {
        /// <summary>
        /// Calculates the value and both first and second derivative of the custom function.
        /// </summary>
        /// <param name="a">The input value</param>
        /// <param name="partials">The object to fill that will hold the output and derivatives of the function</param>
        void Evaluate(double a, Partials1 partials);
    }

    /// <summary>
    /// Describes the behaviour of a bivariate function through the GradGraph.
    /// </summary>
    public interface IGradFunc2
    {
        /// <summary>
        /// Calculates the value and all first and second partial derivatives of the custom function.
        /// </summary>
        /// <param name="a"></param>
        /// <param name="b"></param>
        /// <param name="partials">The object to fill that will hold the output and derivatives of the function</param>
        void Evaluate(double a, double b, Partials2 partials);
    }

    /// <summary>
    /// Describes the behaviour of a N-variate function throught the GradGraph.
    /// </summary>
    public interface IGradFuncN
    {
        /// <summary>
        /// Take in the N-length span x and calculate the output, first, and second partial derivatives for this function.
        /// Anything not set is treated as 0.
        /// </summary>
        /// <param name="x">The N-length input span holding the input values.</param>
        /// <param name="partials">The PartialsN instance to write the output, first, and second partial derivative to.</param>
        void Evaluate(ReadOnlySpan<double> x, PartialsN partials);
    }


}