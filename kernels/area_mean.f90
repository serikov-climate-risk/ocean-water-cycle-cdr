! Weighted mean of every time step over the cells that hold a value.
! The C layout field(steps, cells) is field(cells, steps) in Fortran order.
subroutine area_mean_fortran(field, weight, steps, cells, result) bind(c, name="area_mean_fortran")
    use, intrinsic :: iso_c_binding, only: c_float, c_double, c_long
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
    implicit none
    integer(c_long), value, intent(in) :: steps, cells
    real(c_float), intent(in) :: field(cells, steps)
    real(c_double), intent(in) :: weight(cells)
    real(c_double), intent(out) :: result(steps)
    integer(c_long) :: t, c
    real(c_double) :: total, partial

    do t = 1, steps
        total = 0.0_c_double
        partial = 0.0_c_double
        do c = 1, cells
            if (ieee_is_finite(field(c, t))) then
                total = total + weight(c)
                partial = partial + weight(c) * real(field(c, t), c_double)
            end if
        end do
        if (total > 0.0_c_double) then
            result(t) = partial / total
        else
            result(t) = ieee_value(0.0_c_double, ieee_quiet_nan)
        end if
    end do
end subroutine area_mean_fortran
