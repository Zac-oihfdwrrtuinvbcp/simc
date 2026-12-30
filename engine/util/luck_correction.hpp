// ==========================================================================
// Dedmonwakeen's Raid DPS/TPS Simulator.
// Send questions to natehieter@gmail.com
// ==========================================================================

#pragma once

#include "config.hpp"

#include <array>
#include <cmath>
#include <cstddef>

// Control variates: a "luck" value is the sum over an iteration of (outcome - its known chance) of some random rolls. Its
// true average is exactly 0, so the part of the metric that follows it can be subtracted: same average, less noise.
struct luck_correction_t
{
  static constexpr size_t SIZE = 3;
  using luck_t = std::array<double, SIZE>;

  struct result_t
  {
    double mean = 0, mean_std_dev = 0, variance_removed = 0;
    std::array<double, SIZE> luck_mean{}, slope{};
  };

  double n = 0;
  // running means and sums of products of deviations; index SIZE is the metric
  std::array<double, SIZE + 1> mean{};
  std::array<std::array<double, SIZE + 1>, SIZE + 1> dev{};

  void add( const luck_t& luck, double metric )
  {
    std::array<double, SIZE + 1> d;
    n += 1;
    for ( size_t i = 0; i <= SIZE; i++ )
      d[ i ] = ( i < SIZE ? luck[ i ] : metric ) - mean[ i ];
    for ( size_t i = 0; i <= SIZE; i++ )
      for ( size_t j = 0; j <= SIZE; j++ )
        dev[ i ][ j ] += d[ i ] * d[ j ] * ( n - 1 ) / n;
    for ( size_t i = 0; i <= SIZE; i++ )
      mean[ i ] += d[ i ] / n;
  }

  void merge( const luck_correction_t& o )
  {
    if ( o.n == 0 )
      return;
    const double total = n + o.n;
    for ( size_t i = 0; i <= SIZE; i++ )
      for ( size_t j = 0; j <= SIZE; j++ )
        dev[ i ][ j ] += o.dev[ i ][ j ] + ( o.mean[ i ] - mean[ i ] ) * ( o.mean[ j ] - mean[ j ] ) * n * o.n / total;
    for ( size_t i = 0; i <= SIZE; i++ )
      mean[ i ] += ( o.mean[ i ] - mean[ i ] ) * o.n / total;
    n = total;
  }

  // Least squares of the metric on the luck values, read at luck = 0. Luck values that never vary are left out.
  result_t analyze() const
  {
    result_t r;
    r.mean = mean[ SIZE ];
    if ( n < 2 )
      return r;

    // Gauss-Jordan on [ luck products | metric products, luck means ]
    double a[ SIZE ][ SIZE + 2 ];
    bool used[ SIZE ];
    size_t k = 0;
    for ( size_t i = 0; i < SIZE; i++ )
    {
      for ( size_t j = 0; j <= SIZE; j++ )
        a[ i ][ j ] = dev[ i ][ j ];
      a[ i ][ SIZE + 1 ] = mean[ i ];
    }
    for ( size_t c = 0; c < SIZE; c++ )
    {
      used[ c ] = a[ c ][ c ] > 1e-9 * n && a[ c ][ c ] > 1e-9 * dev[ c ][ c ];
      if ( !used[ c ] )
        continue;
      k++;
      const double pivot = a[ c ][ c ];
      for ( double& v : a[ c ] )
        v /= pivot;
      for ( size_t i = 0; i < SIZE; i++ )
      {
        if ( i == c )
          continue;
        const double f = a[ i ][ c ];
        for ( size_t j = 0; j < SIZE + 2; j++ )
          a[ i ][ j ] -= f * a[ c ][ j ];
      }
    }

    double rest = dev[ SIZE ][ SIZE ], distance = 0;
    if ( n > k + 2 )
    {
      for ( size_t i = 0; i < SIZE; i++ )
      {
        if ( !used[ i ] )
          continue;
        r.slope[ i ] = a[ i ][ SIZE ];
        r.luck_mean[ i ] = mean[ i ];
        r.mean -= r.slope[ i ] * mean[ i ];
        rest -= r.slope[ i ] * dev[ i ][ SIZE ];
        distance += a[ i ][ SIZE + 1 ] * mean[ i ];
      }
    }
    else
      k = 0;

    const double variance = std::fmax( rest, 0.0 ) / ( n - 1 - k );
    r.mean_std_dev = std::sqrt( variance * ( 1.0 / n + distance ) );
    if ( dev[ SIZE ][ SIZE ] > 0 )
      r.variance_removed = 1.0 - variance / ( dev[ SIZE ][ SIZE ] / ( n - 1 ) );
    return r;
  }
};
