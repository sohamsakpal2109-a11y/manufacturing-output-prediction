# Manufacturing Recommendations

The application uses model predictions and training-data IQR reference ranges to support operational review. These are decision-support recommendations, not guaranteed optimal machine settings.

1. Investigate configurations predicted below the underperformance threshold.
2. Review cycle-time and total-cycle-time conditions when output is low.
3. Review efficiency score and machine utilization for low predicted output.
4. Review maintenance conditions when machine parameters are outside the training-data IQR reference range.
5. Compare shift, machine type and material grade performance using the EDA dashboard before changing production settings.
6. Validate any machine-setting change with production/safety personnel before applying it to real equipment.
